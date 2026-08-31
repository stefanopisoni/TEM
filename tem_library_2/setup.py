"""
Setup configuration for the TEM (Tensor-Network Error Mitigation) library.
"""
from setuptools import setup, find_packages
import os

here = os.path.abspath(os.path.dirname(__file__))

with open(os.path.join(here, "README.md"), encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="tem-library",
    version="1.0.0",
    description="Tensor-Network Error Mitigation for near-term quantum computing (CPU)",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="TEM Library Contributors",
    license="MIT",
    python_requires=">=3.9",
    packages=find_packages(exclude=["tests*", "examples*", "docs*"]),
    install_requires=[
        "numpy>=1.24",
        "scipy>=1.10",
    ],
    extras_require={
        "dev": ["pytest>=7.0", "reportlab>=3.6"],
        "qiskit": ["qiskit>=0.45", "qiskit-aer>=0.13"],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Physics",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    keywords="quantum computing error mitigation tensor network MPO PTM near-term NISQ",
)
