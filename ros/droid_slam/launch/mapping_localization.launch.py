"""Localize a replayed D435 run in the refined metric mapping map."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

from droid_slam.bootstrap import repository


def generate_launch_description():
    share = Path(get_package_share_directory('droid_slam'))
    arguments = {
        'map_path': str(repository() / 'outputs/mapping/reconstruction1.pth'),
        'params_file': str(share / 'config/mapping_localization.yaml'),
        'output_dir': '',
        'known_start': 'true',
        'show_gui': 'true',
        'show_preview': 'true',
        'use_sim_time': 'true',
        'publish_tf': 'true',
    }
    return LaunchDescription([
        *[DeclareLaunchArgument(name, default_value=value) for name, value in arguments.items()],
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(share / 'launch/localization.launch.py')),
            launch_arguments={name: LaunchConfiguration(name) for name in arguments}.items()),
    ])
