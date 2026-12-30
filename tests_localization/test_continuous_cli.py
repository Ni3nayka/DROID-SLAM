"""CPU CLI test with a real VFR PyAV file and controlled map/native estimates."""

import csv
from argparse import Namespace
from dataclasses import asdict
from fractions import Fraction
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

import localize_fixed_map
from localization.continuous.tracker import ContinuousConfig
from test_continuous import MockNative, MockSolver, candidate, image


class ContinuousCLITests(unittest.TestCase):
    def test_video_repeats_pts_and_provenance(self):
        import av
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); map_path=root/'map.pth'; video=root/'video.mkv'
            calib=root/'calib.txt'; weights=root/'mock.pth'; output=root/'output'
            torch.save({'images':torch.zeros((2,3,64,64),dtype=torch.uint8),
                        'disps':torch.full((2,64,64),.25),
                        'poses':torch.tensor([[0.,0.,0.,0.,0.,0.,1.],[1.,0.,0.,0.,0.,0.,1.]]),
                        'intrinsics':torch.tensor([[10.,10.,4.,4.]]*2),'tstamps':torch.tensor([0.,1.])},map_path)
            calib.write_text('100 100 32 32\n');weights.write_bytes(b'fake')
            codes=[0,0,1,1,2,3,3,4,4,5,5]
            pts=[100,133,190,223,290,330,363,420,453,490,523]
            with av.open(str(video),'w') as container:
                stream=container.add_stream('ffv1',rate=30);stream.width=stream.height=64
                stream.pix_fmt='bgr0';stream.time_base=Fraction(1,1000);stream.codec_context.time_base=Fraction(1,1000)
                for code,stamp in zip(codes,pts):
                    frame=av.VideoFrame.from_ndarray(image(code),format='bgr24');frame.pts=stamp;frame.time_base=Fraction(1,1000)
                    for packet in stream.encode(frame):container.mux(packet)
                for packet in stream.encode():container.mux(packet)
            base_args=['--continuous','--map',str(map_path),'--video',str(video),
                       '--calib',str(calib),'--calib-size','64','64','--weights',str(weights)]

            def run_with_buffer(directory, requested, legacy_namespace=False):
                extra=[] if requested is None else ['--odometry-buffer',str(requested)]
                args=localize_fixed_map.parse_args(base_args+['--output',str(directory)]+extra)
                if legacy_namespace:
                    del args.odometry_buffer
                native=MockNative()
                solver=MockSolver({0:[0,0,0],1:[.2,0,0],2:[.4,0,0],4:[.8,0,0],5:[1.05,0,0]})
                db=Mock()
                db.localize.return_value=(candidate([0,0,0]).pose,'ok')
                with patch.object(localize_fixed_map,'create_solver',return_value=solver), \
                     patch.object(localize_fixed_map,'create_continuous_native',return_value=native) as factory, \
                     patch.object(localize_fixed_map.FeatureDatabase,'build',return_value=db):
                    report=localize_fixed_map.run(args)
                factory.assert_called_once()
                native_config=factory.call_args.args[1]
                meta=json.loads((directory/'metadata.json').read_text())
                expected=ContinuousConfig().native.buffer if requested is None else requested
                self.assertEqual(native_config.buffer,expected)
                self.assertEqual(meta['continuous']['native'],asdict(native_config))
                self.assertEqual(meta['continuous']['native']['buffer'],expected)
                return args,report,db,meta

            args,report,db,default_meta=run_with_buffer(output,None)
            self.assertEqual(default_meta['continuous']['native']['buffer'],256)
            for requested in (512,10):
                with self.subTest(buffer=requested):
                    _,alternate,_,meta=run_with_buffer(root/f'output-{requested}',requested)
                    self.assertTrue(alternate['completed'])
                    config=meta['continuous']
                    config['native']['buffer']=256
                    self.assertEqual(config,default_meta['continuous'])
            _,legacy,_,legacy_meta=run_with_buffer(root/'output-legacy',None,legacy_namespace=True)
            self.assertTrue(legacy['completed'])
            self.assertEqual(legacy_meta['continuous'],default_meta['continuous'])
            self.assertTrue(report['completed']);self.assertEqual(report['processed_frames'],len(codes))
            self.assertEqual(report['distinct_frames'],6);self.assertEqual(report['repeat_frames'],5)
            self.assertEqual(db.localize.call_count,1)
            rows=list(csv.DictReader((output/'trajectory.csv').open()))
            diagnostics=[json.loads(line) for line in (output/'diagnostics.jsonl').read_text().splitlines()]
            self.assertEqual([int(r['pts']) for r in rows],pts)
            self.assertEqual([d['pts'] for d in diagnostics],pts)
            self.assertEqual(sum(r['status']=='relocalized' for r in rows),1)
            self.assertEqual(sum(int(r['direct']) for r in rows),4)
            self.assertEqual(report['direct_measurements'],4)
            self.assertEqual(report['odometry_distinct_frames'],2)
            self.assertEqual(report['valid_pose_rows'],len(codes))
            self.assertLess(report['localized_fraction'],report['valid_pose_fraction'])
            for i,row in enumerate(rows):
                if row['repeat']=='1':
                    rep=rows[int(row['representative_frame'])]
                    self.assertEqual([row[k] for k in ('x','y','z','qx','qy','qz','qw')], [rep[k] for k in ('x','y','z','qx','qy','qz','qw')])
                    self.assertEqual(row['direct'],'0')
                    self.assertIsNone(diagnostics[i]['relative'])
            meta=json.loads((output/'metadata.json').read_text())
            self.assertEqual(meta['mode'],'droid_fixed_map_continuous')
            self.assertEqual(meta['video']['first_pts_seconds'],.1)
            with self.assertRaisesRegex(ValueError,'protected'):
                localize_fixed_map.run(args)

    def test_invalid_cli_combinations_block_before_outputs(self):
        base=['--map','map.pth','--calib','calib.txt','--output','out']
        continuous=base+['--continuous','--video','video.mp4']
        for extra in (['--image','image.png'],['--video','video.mp4','--window-size','2']):
            with self.assertRaises(SystemExit):
                localize_fixed_map.parse_args(base+['--continuous']+extra)
            with self.assertRaises(SystemExit):
                localize_fixed_map.parse_args(base+['--continuous','--odometry-buffer','512']+extra)
        for value in ('0','-1','9','3.5','text'):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                localize_fixed_map.parse_args(continuous+['--odometry-buffer',value])
        for source in (['--video','video.mp4'],['--image','image.png']):
            with self.assertRaises(SystemExit):
                localize_fixed_map.parse_args(base+source+['--odometry-buffer','512'])
        self.assertEqual(localize_fixed_map.parse_args(continuous+['--odometry-buffer','10']).odometry_buffer,10)
        self.assertIsNone(localize_fixed_map.parse_args(base+['--image','image.png']).odometry_buffer)
        self.assertIsNone(localize_fixed_map.parse_args(base+['--video','video.mp4','--window-size','2']).odometry_buffer)
        with self.assertRaises(SystemExit) as help_result:
            localize_fixed_map.parse_args(['--help'])
        self.assertEqual(help_result.exception.code,0)

    def test_invalid_programmatic_options_fail_before_side_effects(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'never-created'
            base=dict(continuous=True,odometry_buffer=512,window_size=1,
                      image=None,video=Path('video.mp4'),output=output)
            cases=[dict(odometry_buffer=value) for value in (0,-1,9,10.5,'512',True)]
            cases+=[dict(continuous=False),dict(window_size=2),dict(image=Path('image.png'),video=None),dict(video=None)]
            with patch.object(localize_fixed_map,'_check_output') as check_output, \
                 patch.object(localize_fixed_map.ReferenceMap,'load') as map_load, \
                 patch.object(localize_fixed_map,'create_solver') as solver, \
                 patch.object(localize_fixed_map,'create_continuous_native') as native, \
                 patch.object(localize_fixed_map,'Preprocessor') as preprocessor, \
                 patch.object(localize_fixed_map.FeatureDatabase,'build') as database:
                for case in cases:
                    with self.subTest(case=case), self.assertRaises(ValueError):
                        localize_fixed_map.run(Namespace(**(base|case)))
                for case in cases:
                    if case.get('continuous') is False:
                        continue
                    with self.subTest(direct_continuous=case), self.assertRaises(ValueError):
                        localize_fixed_map.run_continuous(Namespace(**(base|case)))
                for operation in (check_output,map_load,solver,native,preprocessor,database):
                    operation.assert_not_called()
            self.assertFalse(output.exists())


if __name__=='__main__':unittest.main()
