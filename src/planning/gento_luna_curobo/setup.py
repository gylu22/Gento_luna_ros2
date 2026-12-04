from glob import glob
from setuptools import find_packages, setup


package_name = "gento_luna_curobo"


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=("test",)),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (
            f"share/{package_name}/config",
            glob("config/*.yml") + glob("config/*.yaml"),
        ),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
        (f"lib/{package_name}", glob("scripts/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="kk",
    maintainer_email="kk@test.com",
    description="CuRobo v2 planning adapter and configuration for Gento Luna.",
    license="Apache-2.0",
    tests_require=["pytest"],
)
