from setuptools import find_namespace_packages, setup

setup(
    name="maniflow",
    packages=find_namespace_packages(
        include=("maniflow", "maniflow.*"),
        exclude=("maniflow.egg-info", "maniflow.egg-info.*"),
    ),
    include_package_data=True,
    package_data={
        "": ["*.yaml", "*.yml", "*.json", "*.txt", "*.md"],
    },
    zip_safe=False,
)
