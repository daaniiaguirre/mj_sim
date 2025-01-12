# mj_sim

A repository to demonstrate, implement, test and learn control in MuJoCo.

## Table of Contents

- [mj\_sim](#mj_sim)
  - [Table of Contents](#table-of-contents)
  - [Setup](#setup)
    - [Getting Repository](#getting-repository)
    - [Setting up a Virtual Environment](#setting-up-a-virtual-environment)
    - [Activating a Virtual Environmentv](#activating-a-virtual-environmentv)
    - [Installing Dependencies](#installing-dependencies)
  - [Usage](#usage)
    - [Running Demo](#running-demo)
- [Learning](#learning)
  - [Demo](#demo)
- [Docs](#docs)
- [Nice to have](#nice-to-have)
- [Cite this work](#cite-this-work)

## Setup

### Getting Repository
To get the repository clone it into your directory of choice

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
sudo apt install python3.12-venv   # For Linux (Debian/Ubuntu)
```


```bash
pip install virtualenv            # For Windows, assuming pip is installed (guide: https://phoenixnap.com/kb/install-pip-windows)
```

```bash
brew install virtualenv           # For MacOS
```

Once installed, you can **create a virtual environment** by executing the following commands:

```bash
python3.12 -m venv venv            # Linux (Ubuntu) and MacOS
```
```bash
virtualenv --python C:\Path\To\Python\python.exe venv            # Windows
```

### Activating a Virtual Environmentv
```bash
source venv/bin/activate          # Activate the virtual environment (Linux/Macos)
```
```bash
venv\Scripts\activate             # Activate the virtual environment (Windows)
```

### Installing Dependencies

After activating the virtual environment, you can install the project dependencies using pip. `mj_sim` uses [poetry](https://python-poetry.org/docs/) for managing dependencies and can thus be installed using
```bash
pip install poetry
``` 
Once poetry is installed in your virtual environment, install the project dependencies using 
```bash
poetry install
```
in the root of the project. Poetry will then install your project dependencies.

> [!WARNING]
> In case your poetry installation seems to run forever, kill the process and run the following 
> ```bash
> export PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring
> ```
> and try again.


 It's common practice to store dependencies in a `requirements.txt` file. Install the dependencies with the following command:

```bash
pip install -r requirements.txt
```

## Usage

To use the repository, simply create a new controller in the `ctrl/` directory. Currently, two examples are present to use as guidelines. Ensure your controller inherits the step function from `BaseController` to enforce consistency.

### Running Demo

To run a demo of the project, execute the following command:

```bash
python3 -m sims.control_ur5e  # Linux
mjpython -m sims.control_ur5e # MacOS
Python -m sims.control_ur5e   # Windows
```

The default controller is an operational space impedance controller. A hotkey (`Space`) is set to move the robot down to make contact with the table. </par>

This can be seen here

![test](public/docs/opspace_demo.gif)

The manipulator is equipped with a force-torque sensor to measure forces as shown in the bottom right of the GIF above.

# Learning

## Demo

The learning demo can be run after installing the additional learning package.
```bash
python -m learning.demo
```

# Docs

A static website is generatd using [`pdoc`](https://pdoc.dev/) and can be found in `public/`. Access the documentation through 
```bash
<your-webbrowser-of-choise> public/index.html # e.g. firefox public/index.html
```
or online through the link found [here](https://sdurobotics.pages.sdu.dk/teaching/mj_sim/).

In case of generating pdoc documentation fails, remember to enable pdoc subprocess execution i.e.

```bash
export PDOC_ALLOW_EXEC=1
```

In case poetry hangs forever when installing, run
```bash
export PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring
```

# Nice to have

In case you are using [vscode](https://code.visualstudio.com/download) native type hinting is not a default for the MuJoCo bindings. To add this look here [here](https://github.com/google-deepmind/mujoco/issues/1292) i.e.

```bash
pip install pybind11-stubgen
```
```bash
pybind11-stubgen mujoco -o ./typings/
```
For more documentation see [here](https://github.com/sizmailov/pybind11-stubgen).

# Cite this work
To cite this work using `bibtex` please use the following
```bibtex
@misc{staven2024mjsim,
  author       = {Staven, Victor M},
  title        = {mj\_sim},
  version      = {3.0.0},
  year         = {2024},
  howpublished = {\url{https://gitlab.sdu.dk/sdurobotics/teaching/mj_sim}},
  note         = {A repository to demonstrate, implement, test and learn control in MuJoCo.},
}
```
