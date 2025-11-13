from glob import glob
from setuptools import find_packages, setup

package_name = "foxglove_yolo"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ROS2 Jazzy Docker",
    maintainer_email="dev@example.com",
    description="YOLO (ONNX Runtime) inference node that publishes Foxglove annotations and annotated frames.",
    license="Apache License 2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "foxglove_yolo_node = foxglove_yolo.yolo_node:main",
        ],
    },
)
