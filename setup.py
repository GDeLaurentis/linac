from setuptools import setup, find_packages
from pathlib import Path

this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text()

with (this_directory / "linac" / "version.py").open() as f:
    version = f.read().split(" = '")[1].split("'\n")[0]


extras = {
    'cuda': [
        # PyCUDA 2026.1 uses Python 3.10+ union type syntax, breaking Python 3.9.
        "pycuda<2026; python_version<'3.10'",
        "pycuda; python_version>='3.10'",
    ],
    'dev': ['mpmath', 'galois', 'diskcache', 'pytest', 'pytest-cov', 'flake8'],
}
extras['full'] = extras['cuda'] + extras['dev']


setup(
    name='linac',
    version=version,
    license='GPL-3.0-or-later',
    description='Linear Algebra with CUDA',
    long_description=long_description,
    long_description_content_type='text/markdown',
    author='Giuseppe De Laurentis',
    author_email='g.dl@hotmail.it',
    packages=find_packages(),
    include_package_data=True,
    package_data={
        'linac': ['*.cu', ],
        "linac.cpp_acceleration": ["Barrett32.h", "Barrett32.cpp", "matmul_barrett32.cpp"],
    },
    install_requires=[
        'numpy',
        'pycoretools',
        'pyadic',
        'syngular',
    ],
    extras_require=extras,
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'Topic :: Scientific/Engineering :: Physics',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
        'Programming Language :: Python :: 3.13',
    ],
)
