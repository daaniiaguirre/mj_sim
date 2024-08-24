import os
import subprocess
import sys

# Set environment variable to allow pdoc to execute subprocesses
os.environ["PDOC_ALLOW_EXEC"] = "1"

# Define the output directory for the documentation
output_dir = "docs"


# Function to collect all Python modules and packages
def collect_modules(base_dir):
    modules = []
    for root, dirs, files in os.walk(base_dir):
        # Skip virtual environments and the docs directory
        if "venv" in root or "docs" in root:
            continue

        # Identify Python files and packages
        for file in files:
            if file.endswith(".py") and file != "__init__.py":
                module_path = os.path.join(root, file)
                module_name = (
                    os.path.relpath(module_path, base_dir)
                    .replace("/", ".")
                    .replace(".py", "")
                )
                modules.append(module_name)

        # Identify packages (directories containing an __init__.py)
        if "__init__.py" in files:
            package_name = os.path.relpath(root, base_dir).replace("/", ".")
            modules.append(package_name)

    return modules


# Get the project root (current working directory)
project_root = os.getcwd()

# Collect all modules and packages in the project
modules = collect_modules(project_root)

# Generate documentation for each module/package
for module in modules:
    try:
        subprocess.run(["pdoc", "--output-dir", output_dir, module], check=True)
        print(f"Successfully generated documentation for {module}")
    except subprocess.CalledProcessError as e:
        print(f"Failed to generate documentation for {module}: {str(e)}")

print("Documentation generation complete.")
