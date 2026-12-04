
from setuptools import setup, find_packages
import os

def read_README():
    with open(os.path.join(os.path.dirname(__file__), 'README.md'), encoding='utf-8') as f:
        return f.read()

setup(
    name='huff',
    version='1.9.18',
    description='huff: Market Area Analysis in Python',

    packages=find_packages(where="src", include=[
        "huff",
        "huff.*",
    ]),

    package_dir={
        "": "src",
    },

    include_package_data=False,

    long_description=read_README(),
    long_description_content_type='text/markdown',
    author='Thomas Wieland',
    author_email='geowieland@googlemail.com',
    license_files=["LICENSE"],

    package_data={
        'huff': [
            'tests/data/**/*',
            'examples/**/*.py',
            'examples/data/**/*',
        ],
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
)