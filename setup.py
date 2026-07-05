from setuptools import find_packages, setup
from typing import List


def get_requirements(file_path: str) -> List[str]:
    """
    Reads the requirements.txt file and returns a list of dependencies.
    Removes '-e .' if present.
    """
    with open(file_path, "r") as file:
        requirements = [req.strip() for req in file.readlines()]

    if "-e ." in requirements:
        requirements.remove("-e .")

    return requirements


setup(
    name="game-success-prediction",
    version="0.0.1",
    author="Sarthak Negi",
    author_email="sarthaknegi@gmail.com",
    description="Machine Learning project to predict video game success using pre-release features.",
    packages=find_packages(),
    install_requires=get_requirements("requirements.txt"),
)