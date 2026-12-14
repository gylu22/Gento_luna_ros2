from glob import glob

from setuptools import find_packages, setup

package_name = "gento_luna_manipulation"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=("test",)),
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            [f"resource/{package_name}"],
        ),
        (f"share/{package_name}", ["package.xml", "README.md"]),
        (f"share/{package_name}/config", glob("config/*.yaml")),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="kk",
    maintainer_email="kk@test.com",
    description="Simulation grasp task coordination for Gento Luna.",
    license="Apache-2.0",
    extras_require={
        "test": [
            "pytest",
        ],
    },
    entry_points={
        "console_scripts": [
            "grasp_task_coordinator_node = "
            "gento_luna_manipulation.grasp_task_coordinator_node:main",
            "grasp_object_client = "
            "gento_luna_manipulation.grasp_object_client:main",
            "place_object_client = "
            "gento_luna_manipulation.place_object_client:main",
            "pick_and_place_client = "
            "gento_luna_manipulation.pick_and_place_client:main",
            "multi_pick_and_place_client = "
            "gento_luna_manipulation.multi_pick_and_place_client:main",
            "dual_arm_coordinator_node = "
            "gento_luna_manipulation.dual_arm_coordinator_node:main",
            "dual_arm_pick_place_client = "
            "gento_luna_manipulation.dual_arm_pick_place_client:main",
        ],
    },
)
