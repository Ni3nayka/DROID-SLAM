"""Preserve one output per source row and resolve repeats after graph correction."""

import json
from localization.export import ResultWriter, write_json
from localization.pose import PoseEstimate
from .geometry import pose_vector


EXTRA_FIELDS = ['repeat', 'representative_frame', 'direct', 'generation', 'segment_id', 'chain_id',
              'absolute_source_frame', 'absolute_source_timestamp', 'correction_id', 'scale_to_map',
              'raw_x', 'raw_y', 'raw_z', 'raw_qx', 'raw_qy', 'raw_qz', 'raw_qw']


def resolved(record, records):
    if record.status == 'lost':
        return None, None, None
    representative = records[record.representative_frame] if record.repeat and record.status != 'lost' else record
    return representative.raw, representative.final, representative.correction_id


def encode_record(record, records):
    raw, final, correction = resolved(record, records)
    representative = records[record.representative_frame] if record.repeat and record.status != 'lost' else record
    candidate = record.candidate
    measurement = record.measurement
    row = dict(frame_index=record.index, timestamp_sec=record.timestamp, pts=record.sample.pts,
             time_base=record.sample.time_base, timestamp_source=record.sample.timestamp_source,
             status=record.status, reason=record.reason, initialization=record.initialization,
             repeat=record.repeat, representative_frame=record.representative_frame, direct=record.direct,
             generation=representative.generation, segment_id=representative.segment_id, chain_id=representative.chain_id,
             bootstrap_pnp_calls=record.bootstrap_pnp_calls, repeat_mae=record.repeat_mae,
             repeat_luma_source=record.repeat_luma_source,
             raw_pose=pose_vector(raw), final_pose=pose_vector(final), absolute_candidate=pose_vector(record.absolute_pose),
             absolute_source_frame=record.absolute_source_frame, absolute_source_timestamp=record.absolute_source_timestamp,
             reference_ids=list(record.refs), dense=candidate.diagnostics if candidate else None,
             score=candidate.score if candidate else None, attempts=record.attempts,
             native_pose=pose_vector(measurement.native_pose) if measurement else None,
             relative=measurement.relative.tolist() if measurement and measurement.relative is not None else None,
             relative_evidence=measurement.evidence if measurement else None,
             chain_pose=pose_vector(record.chain_pose), scale=representative.scale_info, scale_check=record.scale_check, bridge=record.bridge,
             recovery=record.recovery, correction_id=correction)
    return row


def append_record(writer, stream, record, records):
    row = encode_record(record, records)
    raw, final, correction = resolved(record, records)
    raw_values = pose_vector(raw) or ['nan'] * 7
    extra = dict(zip(EXTRA_FIELDS[-7:], raw_values))
    representative = records[record.representative_frame] if record.repeat and record.status != 'lost' else record
    extra.update(repeat=int(record.repeat), representative_frame=record.representative_frame, direct=int(record.direct),
                 generation=representative.generation, segment_id=representative.segment_id, chain_id=representative.chain_id,
                 absolute_source_frame=record.absolute_source_frame, absolute_source_timestamp=record.absolute_source_timestamp,
                 correction_id=correction, scale_to_map=(representative.scale_info or {}).get('scale'))
    pose = None
    if final is not None:
        method = 'droid_relative_odometry' if record.status == 'odometry' else 'droid_fixed_map_continuous'
        pose = PoseEstimate.from_camera_pose(final[:3, 3], final[:3, :3], method)
    encoded = json.dumps(row, ensure_ascii=False, allow_nan=False)
    writer.append(record.sample, pose, record.status, record.reason, extra=extra)
    stream.write(encoded + '\n')


def finish_report(writer, tracker, completed, error):
    report = writer.close(completed, error)
    records = tracker.records
    n = len(records)
    distinct = [r for r in records if not r.repeat]
    directly = sum(r.direct for r in distinct)
    odometry = sum(r.status == 'odometry' for r in distinct)
    valid = sum(r.status != 'lost' for r in records)
    intervals = []
    ongoing = None
    for r in records:
        if r.status in ('odometry', 'lost'):
            if ongoing is None:
                ongoing = dict(start_frame=r.index, start_sec=r.timestamp, odometry_rows=0, lost_rows=0)
            ongoing.update(end_frame=r.index, end_sec=r.timestamp)
            ongoing['odometry_rows'] += int(r.status == 'odometry')
            ongoing['lost_rows'] += int(r.status == 'lost')
        elif ongoing is not None:
            intervals.append(ongoing)
            ongoing = None
    if ongoing is not None:intervals.append(ongoing)
    report.update(mode='droid_fixed_map_continuous', distinct_frames=len(distinct), repeat_frames=n - len(distinct),
                  direct_measurements=directly, direct_measurement_fraction=directly / len(distinct) if distinct else 0.,
                  direct_fraction_all_rows=directly / n if n else 0., valid_pose_rows=valid, valid_pose_fraction=valid / n if n else 0.,
                  retained_repeat_rows=sum(r.repeat and r.status != 'lost' for r in records),
                  odometry_distinct_frames=odometry, odometry_rows=sum(r.status == 'odometry' for r in records),
                  absolute_lost_intervals=intervals, tracker_stats=tracker.summary(),
                  localized_fraction_definition='rows with confirmed map provenance, including retained repeats; excludes odometry')
    write_json(writer.directory / 'report.json', report)
    return report
