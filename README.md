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

### Getting Repository
To get the repository clone it into your directory of choice hacks

```bash
git clone git@gitlab.sdu.dk:sdurobotics/teaching/mj_sim.git
```
then go into the repository by
```bash
cd mj_sim
```

### Setting up a Virtual Environment

To isolate the project's dependencies, it's recommended to use a virtual environment. If you haven't already **installed Python's venv module**, you can do so by running:

```bash
sudo apt install python3.8-venv   # For Linux (Debian/Ubuntu)
```

```bash
pip install virtualenv            # For Windows, assuming pip is installed (guide: https://phoenixnap.com/kb/install-pip-windows) 
```

```bash
brew install virtualenv           # For MacOS
``` 

Once installed, you can **create a virtual environment** by executing the following commands:

```bash
python3.8 -m venv venv            # Linux (Ubuntu) and MacOS
```
```bash
virtualenv --python C:\Path\To\Python\python.exe venv            # Windows
```

### Activating a Virtual Environment

```bash
source venv/bin/activate          # Activate the virtual environment (Linux/Macos)
```
```bash
venv\Scripts\activate             # Activate the virtual environment (Windows)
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
python3 main.py  # Linux
mjpython main.py # MacOS
Python main.py   # Windows
```

The default controller is an operational space impedance controller. A hotkey (`Space`) is set to move the robot down to make contact with the table. </par>

This can be seen here

![test](docs/opspace_demo.gif)

The manipulator is equipped with a force-torque sensor to measure forces as shown in the bottom right of the GIF above.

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




