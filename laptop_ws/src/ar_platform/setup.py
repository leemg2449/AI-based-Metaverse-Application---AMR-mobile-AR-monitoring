from glob import glob

from setuptools import setup

package_name = 'ar_platform'

setup(name=package_name, version='0.1.0', packages=[package_name], data_files=[('share/ament_index/resource_index/packages', ['resource/' + package_name]), ('share/' + package_name, ['package.xml']), ('share/' + package_name + '/launch', glob('launch/*.launch.py')), ('share/' + package_name + '/config', glob('config/*')), ('share/' + package_name + '/scripts', glob('scripts/*.sh'))], install_requires=['setuptools'], zip_safe=True, maintainer='MyeongGyu Lee', maintainer_email='user@example.com', description='Platform-side nodes for AMR mobile AR monitoring', license='MIT', entry_points={'console_scripts': ['map_localizer = ar_platform.map_localizer:main', 'ar_bridge = ar_platform.ar_bridge:main', 'path_recorder = ar_platform.path_tools:main_recorder', 'path_publisher = ar_platform.path_tools:main_publisher']})
