# DN/CCE Agent for Grid2Op

Research implementation — Version 0.4

## Overview

The DN/CCE Agent is a research implementation of the DN model (Duality–Nonequilibrium model) and the Combinatorial Compression Engine (CCE) for decision-making in large-scale power systems.

The agent is designed for the Grid2Op framework and has been evaluated using the L2RPN IDF 2023 benchmark.

The approach evaluates the current state of the power system through structural indicators and searches for control actions within a compressed candidate space.

The current implementation combines three physical control channels:

- Energy storage control
- Generator redispatch
- Network topology reconfiguration (set_bus)

Candidate actions are evaluated using a common structural objective function.

## Structural Risk Function

The controller evaluates candidate actions using the structural risk function:

Ŝ = ΔN · (1 + γΔD)

where:

- ΔN characterizes external system stress.
- ΔD characterizes internal structural heterogeneity.
- γ is a weighting coefficient.

The controller evaluates predicted system states to select control actions.

## Controller Architecture

The controller consists of four major stages:

1. State evaluation — transformation of the current observation into structural indicators.

2. Candidate generation — construction of possible control actions using storage, redispatch and topology control.

3. Combinatorial Compression Engine (CCE) — construction of a compact candidate set and evaluation through forward simulation.

4. Candidate selection — selection of an action based on predicted structural risk and operational constraints.

## Repository Structure

    dn-cce-agent/
    ├── examples/
    │   └── run_idf2023.py
    ├── submission/
    │   ├── __init__.py
    │   ├── dn_controller.py
    │   └── my_agent.py
    ├── requirements.txt
    └── README.md

## Installation

Clone the repository:

```bash
git clone https://github.com/Zhenis-ref/dn-cce-agent.git
cd dn-cce-agent
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Example

```bash
python examples/run_idf2023.py
```

The reference experiment was conducted using:

- Python 3.12.3
- NumPy 1.26.4
- Grid2Op 1.12.5
- PandaPower 3.4.0

## Reference Experiment

Environment: L2RPN IDF 2023

The benchmark represents a power system containing:

- 118 substations
- 186 transmission lines
- 62 generators
- 99 loads
- 7 energy storage units

Experimental configuration:

- Chronic: 0
- Random seed: 20260626
- Evaluation horizon: 300 steps

| Metric | Result |
|---|---:|
| Do Nothing baseline | 9 steps |
| DN/CCE Agent | 300 steps |
| Agent decisions | 300 |
| Evaluated candidates | 5,400 |
| Executed control actions | 57 |
| Storage actions | 31 |
| Redispatch actions | 15 |
| Topology actions | 11 |

The DN/CCE Agent completed the full 300-step evaluation horizon in the reference scenario.

These results were obtained using the original v0.4 implementation in a specific benchmark scenario. They do not constitute independent validation or demonstrate general performance across all power system operating conditions.

Independent testing and comparative evaluation are encouraged.

## Research and Industrial Applications

This repository is intended to facilitate scientific research, experimental evaluation and independent validation of the DN/CCE approach.

Research and experimental evaluation by universities, research institutions and industrial organizations are encouraged, subject to the repository license.

Industrial deployment and commercial exploitation require a separate written licensing agreement with the rights holder.

## Intellectual Property

The DN/CCE technology is the subject of international patent applications.

Published international patent application:

- WO2026155638

Publication of this research implementation does not constitute a general waiver of intellectual property rights.

Please refer to the LICENSE, NOTICE.md and PATENT_NOTICE.md files for the applicable terms.

## Author

Zhengis Tileubay

Developer of the DN model and the Combinatorial Compression Engine (CCE).

## Acknowledgements

Thanks to Benjamin Donnot for his feedback and assistance with presenting the DN/CCE Agent to the Grid2Op community.

## Related Projects

- [Grid2Op](https://github.com/Grid2op/grid2op)
- [DN-Controller-Grid2Op](https://github.com/Zhenis-ref/DN-Controller-Grid2Op)

## Contact

For research collaboration, independent evaluation and commercial licensing inquiries, please contact the author through the GitHub profile:

https://github.com/Zhenis-ref

Copyright © 2026 Zhengis Tileubay.
