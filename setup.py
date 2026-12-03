from setuptools import setup, find_packages
import os

def read_README():
    with open(os.path.join(os.path.dirname(__file__), 'README.md'), encoding='utf-8') as f:
        return f.read()
    
setup(
    name='huff',
    version='1.9.17',
    description='huff: Market Area Analysis in Python',
    packages=find_packages(where="src") + find_packages(include=[
        "examples",
        "examples.*",
        "tests",
        "tests.*",
    ]),
    package_dir={
        "": "src",
        "examples": "examples",
        "tests": "tests",
    },
    include_package_data=True,
    long_description=read_README(),
    long_description_content_type='text/markdown',
    author='Thomas Wieland',
    author_email='geowieland@googlemail.com',
    license_files=["LICENSE"],
    package_data={
        'huff': ['tests/data/*'],
        'examples': ['data/*', 'data/**/*'],
        'tests': ['data/*', 'data/**/*'],
    },
    install_requires=[
        'geopandas',
        'pandas',
        'numpy',
        'statsmodels>=0.14.5',
        'scipy>=1.17',
        'scikit-learn',
        'shapely',
        'requests<3.0',
        'matplotlib',
        'pillow',
        'openpyxl',
        'xgboost',
    ],
    extras_require={
        "optional": [
        'lightgbm',
        'xgboost',
        ]
    },
    test_suite='huff.tests',
)