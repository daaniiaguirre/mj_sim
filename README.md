# mj_sim

A repository to demonstrate, implement, test and learn control in MuJoCo.

## Table of Contents

1. [Setup](#Setup)
3. [Installation](#installation)
   - [Setting up a Virtual Environment](#setting-up-virtual-environment)
   - [Installing Dependencies](#installing-dependencies)
4. [Usage](#usage)
   - [Running Demo](#running-demo)

## Setup

### Setting up a Virtual Environment

To isolate the project's dependencies, it's recommended to use a virtual environment. If you haven't already installed Python's venv module, you can do so by running:

```bash
sudo apt install python3-venv  # For Debian/Ubuntu
```

Once installed, you can create a virtual environment by executing the following commands:

```bash
python3 -m venv venv            # Create a virtual environment
source venv/bin/activate        # Activate the virtual environment (Linux/Mac)
venv\Scripts\activate           # Activate the virtual environment (Windows)
```

### Installing Dependencies

After activating the virtual environment, you can install the project dependencies using pip. It's common practice to store dependencies in a `requirements.txt` file. Install the dependencies with the following command:

```bash
pip install -r requirements.txt
```

## Usage

To use the repository, simply create a new controller in the `ctrl/` directory. Currently, two examples are present to use as guidelines. Ensure your controller inherits the step function from `BaseController` to enforce consistency.

### Running Demo

To run a demo of the project, execute the following command:

```bash
python3 main.py
```

The default controller is an operational space impedance controller. A hotkey is set to move the robot down to make contact with the table. </par>

This can be seen here

![test](docs/opspace_demo.gif)

The manipulator is equipped with a force-torque sensor to measure contact forces.

# Cite this work
To cite this work using `bibtex` please use the following
```bibtex
@misc{staven2024mjsim,
  author       = {Staven, Victor M},
  title        = {mj_sim},
  version      = {1.0},
  year         = {2024},
  howpublished = {\url{https://gitlab.sdu.dk/sdurobotics/teaching/mj_sim}},
  note         = {A repository to demonstrate, implement, test and learn control in MuJoCo.},
}
``` 




