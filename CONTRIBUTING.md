# Contributing to IntelliCanteen

Thank you for your interest in contributing! This document provides guidelines for contributions.

## Code of Conduct

Be respectful, inclusive, and professional in all interactions.

## How to Contribute

### 1. Fork the Repository

```bash
# Click "Fork" on GitHub
git clone https://github.com/YOUR_USERNAME/intellecanteen.git
cd intellecanteen
```

### 2. Create a Feature Branch

```bash
git checkout -b feature/your-feature-name
```

Branch naming conventions:

- `feature/` - New features
- `fix/` - Bug fixes
- `docs/` - Documentation
- `refactor/` - Code refactoring
- `perf/` - Performance improvements

### 3. Make Your Changes

Follow the coding standards:

**Python Style**

```python
# Use type hints
def process_data(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Process data according to configuration.

    Args:
        df: Input dataframe
        config: Configuration dictionary

    Returns:
        Processed dataframe
    """
    pass

# Docstrings: Use Google style
class DataProcessor:
    """Main data processing class.

    Handles aggregation and validation of raw data.

    Attributes:
        config: Configuration parameters
        logger: Logger instance
    """
    pass
```

**File Organization**

```
src/
├── module/
│   ├── __init__.py
│   ├── main.py
│   ├── utils.py
│   └── tests.py
```

### 4. Write Tests

```bash
# Add tests in tests/ directory
# Example: tests/test_preprocessing.py

def test_data_aggregation():
    """Test data aggregation function."""
    input_data = ...
    expected_output = ...
    assert function(input_data) == expected_output
```

Run tests:

```bash
python -m pytest tests/
```

### 5. Update Documentation

- Update README if adding new features
- Add docstrings to functions
- Update relevant .md files in docs/

### 6. Commit Your Changes

```bash
# Use conventional commits
git add .
git commit -m "feat: add new forecasting model

- Implement LightGBM-based meal type classifier
- Add calibration for prediction intervals
- Include comprehensive tests
"
```

Commit message format:

```
<type>(<scope>): <subject>

<body>

<footer>
```

Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `chore`

### 7. Push and Create Pull Request

```bash
git push origin feature/your-feature-name
```

Then create a Pull Request on GitHub with:

- Clear description of changes
- Related issue numbers (e.g., "Fixes #123")
- Screenshots if UI changes
- Performance impact if relevant

## Pull Request Guidelines

### Title Format

- ✅ `feat: add meal-type specific models`
- ✅ `fix: handle missing weather data`
- ❌ `Update code`
- ❌ `Fixed bugs`

### Description Template

```markdown
## Description

Brief description of changes

## Related Issue

Fixes #(issue number)

## Type of Change

- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation update

## Testing

- [ ] Added unit tests
- [ ] Tested locally
- [ ] All tests passing

## Checklist

- [ ] Code follows style guide
- [ ] Documentation updated
- [ ] No new warnings generated
- [ ] Performance impact tested
```

## Development Setup

```bash
# 1. Clone your fork
git clone https://github.com/YOUR_USERNAME/intellecanteen.git
cd intellecanteen

# 2. Add upstream remote
git remote add upstream https://github.com/Abderrahmane-41/intellecanteen.git

# 3. Create virtual environment
python -m venv venv
source venv/bin/activate

# 4. Install development dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt

# 5. Run tests to verify setup
pytest tests/

# 6. Set up pre-commit hooks
pre-commit install
```

## Code Quality Standards

### Linting and Formatting

```bash
# Format code with black
black src/ notebooks/

# Lint with pylint
pylint src/

# Type checking with mypy
mypy src/

# All checks
make lint
```

### Test Coverage

Minimum 80% code coverage required:

```bash
pytest --cov=src tests/
```

### Performance Benchmarks

For model changes, include performance comparison:

```python
import time

# Benchmark new implementation
start = time.time()
result = new_function(data)
duration = time.time() - start

print(f"Execution time: {duration:.2f}s")
print(f"Throughput: {len(data)/duration:.0f} items/sec")
```

## Documentation Standards

### README Format

````markdown
# Feature Name

## Overview

Brief description

## Usage

```python
code example
```
````

## Parameters

| Name   | Type | Description |
| ------ | ---- | ----------- |
| param1 | str  | ...         |

## Example Output

```json
expected output
```

## Performance

- Speed: ...
- Memory: ...

## References

- Link to related docs

````

### Docstring Format

```python
def function_name(param1: str, param2: int) -> dict:
    """Short description.

    Longer description explaining the purpose and behavior
    of the function.

    Args:
        param1: Description of param1
        param2: Description of param2

    Returns:
        Description of return value

    Raises:
        ValueError: When invalid input provided

    Examples:
        >>> function_name("test", 42)
        {'result': ...}
    """
    pass
````

## Issue Reporting

### Bug Report Template

```markdown
## Description

Clear description of the bug

## Steps to Reproduce

1. First step
2. Second step
3. ...

## Expected Behavior

What should happen

## Actual Behavior

What actually happens

## Environment

- Python: 3.9
- OS: Windows/Linux/Mac
- Package version: X.X.X

## Traceback
```

error traceback here

```

## Additional Context
Any other relevant information
```

### Feature Request Template

```markdown
## Description

Clear description of desired feature

## Motivation

Why is this feature needed?

## Proposed Solution

How should it work?

## Alternatives Considered

Other approaches

## Additional Context

Examples, mockups, links
```

## Review Process

1. **Automated Checks**
   - Tests must pass
   - Code coverage ≥80%
   - No linting errors
   - CI/CD pipeline green

2. **Code Review**
   - At least 2 approvals
   - Maintainers review changes
   - Performance impact assessed
   - Documentation reviewed

3. **Merge**
   - Squash commits if needed
   - Merge to main
   - Close related issues
   - Update release notes

## Release Process

Releases follow [Semantic Versioning](https://semver.org/):

- `MAJOR.MINOR.PATCH`
- Example: `1.2.3`

```bash
# Create new release
git tag -a v1.2.3 -m "Release version 1.2.3"
git push origin v1.2.3
```

## Getting Help

- 📚 Read [docs/](docs/) for detailed documentation
- 💬 Open a discussion on GitHub
- 📧 Email: support@intellicanteen.com
- 🐛 Check existing issues before opening new ones

## Recognition

Contributors will be:

- Added to CONTRIBUTORS.md
- Mentioned in release notes
- Credited in README

## Community Guidelines

1. **Respectful Communication**: Treat everyone with respect
2. **Inclusive Environment**: Welcome all backgrounds
3. **Constructive Feedback**: Focus on improvement
4. **No Harassment**: Zero tolerance for harassment
5. **Professional Conduct**: Maintain professional standards

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

Thank you for helping make IntelliCanteen better! 🎉
