from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="intellicanteen",
    version="1.0.0",
    author="Abderrahmane-41",
    author_email="support@intellicanteen.com",
    description="AI-Powered Demand Forecasting for Canteen Operations",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Abderrahmane-41/intellecanteen",
    project_urls={
        "Bug Tracker": "https://github.com/Abderrahmane-41/intellecanteen/issues",
        "Documentation": "https://intellecanteen.readthedocs.io",
        "Source Code": "https://github.com/Abderrahmane-41/intellecanteen",
        "Website": "https://intellicanteen.vercel.app/",
    },
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Information Analysis",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=[
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.3.0",
        "lightgbm>=4.0.0",
        "fastapi>=0.104.0",
        "uvicorn>=0.24.0",
        "pydantic>=2.5.0",
        "requests>=2.31.0",
        "pyyaml>=6.0.0",
        "python-dateutil>=2.8.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.12.0",
            "flake8>=6.1.0",
            "mypy>=1.7.0",
            "jupyter>=1.0.0",
        ],
        "docs": [
            "sphinx>=7.2.0",
            "sphinx-rtd-theme>=2.0.0",
            "mkdocs>=1.5.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "intellicanteen=src.cli:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
