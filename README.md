# \# DN / CCE Agent for Grid2Op

# 

# A research implementation of a DN/CCE agent for power-system control in the Grid2Op environment.

# 

# This repository contains a compact controller that uses the DN model (Duality–Nonequilibrium model) and CCE (Combinatorial Compression Engine) to evaluate the state of a power system, construct a limited set of admissible control candidates, and select an action based on predicted system states.

# 

# The current version of the agent is \*\*DN/CCE v0.4\*\*.

# 

# \## General Idea

# 

# The space of possible control actions in a power system can be very large. The DN/CCE agent does not attempt to exhaustively search the entire action space.

# 

# Instead, at each step it:

# 

# 1\. evaluates the current state of the power system;

# 2\. computes the composite indicators ΔN and ΔD;

# 3\. constructs a limited set of admissible control candidates;

# 4\. simulates the consequences of the selected candidates;

# 5\. compares the resulting states;

# 6\. selects the most appropriate action or retains Do Nothing.

# 

# The current implementation uses three physical control channels:

# 

# \- energy storage control;

# \- generator redispatch;

# \- network topology modification (`set\_bus`).

# 

# No special rules for specific transmission lines or substations are used.

# 

# \## ΔN and ΔD

# 

# In this implementation:

# 

# \- \*\*ΔN\*\* is used as a composite measure of external system stress;

# \- \*\*ΔD\*\* is used as a composite measure of internal structural heterogeneity of the system state.

# 

# These indicators are used by the controller for comparative evaluation of the current and predicted states.

# 

# This repository is primarily intended to demonstrate and reproduce a specific DN/CCE implementation in Grid2Op rather than to provide a complete presentation of the general DN model.

# 

# \## CCE

# 

# CCE is used to limit the computational search.

# 

# Instead of exhaustively searching the action space, the controller constructs a compact candidate set from the available control channels and performs a predictive evaluation of each candidate.

# 

# For the current version:

# 

# ```text

# H1 = 1

# H12 = 12

# CCE\_BUDGET = 18

# ```

# 

# Thus, only a limited number of control candidates are considered at each decision step.

# 

# \## Repository Structure

# 

# ```text

# dn-cce-agent/

# ├── README.md

# ├── requirements.txt

# ├── examples/

# │   └── run\_idf2023.py

# └── submission/

# &#x20;   ├── \_\_init\_\_.py

# &#x20;   ├── dn\_controller.py

# &#x20;   └── my\_agent.py

# ```

# 

# `dn\_controller.py` contains the main DN/CCE controller logic.

# 

# `my\_agent.py` implements the Grid2Op agent interface.

# 

# `\_\_init\_\_.py` provides the agent creation function.

# 

# `examples/run\_idf2023.py` provides a reproducible reference experiment.

# 

# \## Reference Experiment

# 

# DN/CCE v0.4 was tested on a fixed deterministic `l2rpn\_idf\_2023` scenario.

# 

# Reference experiment parameters:

# 

# ```text

# Environment: l2rpn\_idf\_2023

# Chronic ID:  0

# Fixed seed:  20260626

# Horizon:     300 steps

# ```

# 

# The baseline is \*\*Do Nothing\*\* under the same scenario and the same experimental parameters.

# 

# \### Result

# 

# | Metric | Do Nothing | DN/CCE v0.4 |

# |---|---:|---:|

# | Steps survived | 9 | 300 |

# | Experiment horizon | 300 | 300 |

# | Peak rho | — | 1.200641 |

# | Steps with rho > 1.0 | — | 7 |

# 

# Additional DN/CCE v0.4 statistics:

# 

# ```text

# DN actions:           57

# DN decisions:         300

# Candidates checked:   5400

# Accepted candidates:  189

# 

# Action kinds:

# storage:       31

# redispatch:    15

# topology:      11

# do\_nothing:   243

# ```

# 

# In this fixed scenario, the Do Nothing baseline terminated after 9 steps, while DN/CCE v0.4 completed the full 300-step experiment horizon.

# 

# The experiment was subsequently reproduced using the original v0.4 implementation with the same environment, chronic, seed, and horizon. The reproduced results matched the original reference run.

# 

# This result applies specifically to the fixed scenario described above and should not be interpreted as a universal performance estimate for DN/CCE across all Grid2Op environments, scenarios, or operating conditions.

# 

# \## Usage

# 

# The agent follows the standard Grid2Op interface:

# 

# ```python

# from submission import make\_agent

# 

# agent = make\_agent(env, ".")

# ```

# 

# To run the reference experiment from the repository root:

# 

# ```bash

# python3 examples/run\_idf2023.py

# ```

# 

# The full reference experiment can take substantial time because DN/CCE evaluates multiple candidate actions using predictive simulation.

# 

# \## Requirements

# 

# The reproduced reference run used:

# 

# ```text

# Python 3.12.3

# Grid2Op 1.12.5

# PandaPower 3.4.0

# NumPy 1.26.4

# ```

# 

# Required Python packages are listed in `requirements.txt`.

# 

# \## Status

# 

# This project is a research implementation.

# 

# It is not intended for direct control of a real-world power system and is not an industrial power-system control product.

# 

# The purpose of this repository is to provide a compact DN/CCE agent implementation for Grid2Op, enable reproduction of the reference experiment, and provide a basis for further independent testing on other scenarios.

# 

# \## Author

# 

# Zhengis Tileubay

# 

# 2026

