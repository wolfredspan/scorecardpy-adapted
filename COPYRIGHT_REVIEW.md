# Copyright and License Review

This is a practical engineering review, not legal advice.

## Original source code

The adapted code is based on the original `scorecardpy` project:

- Original repository: https://github.com/ShichenXie/scorecardpy
- Original author: Shichen Xie
- Original license: MIT License
- Original copyright notice: `Copyright (c) 2018 Shichen Xie`

The MIT License allows use, copy, modification, distribution, sublicensing, and sale, provided that the copyright notice and permission notice are included in copies or substantial portions of the software.

Action taken in this repository:

- Preserved the MIT License text in `LICENSE`.
- Added upstream credit in `README.md`, `README_zh.md`, and `NOTICE.md`.
- Kept the repository name as `scorecardpy-adapted` to avoid presenting this as the official upstream project.

## Built-in sample data

The package includes `data/germancredit.csv`, which is a built-in sample dataset used by `scorecardpy.germancredit()`.

The German Credit / Statlog German Credit dataset is published by the UCI Machine Learning Repository and is listed as CC BY 4.0. Attribution should be kept when redistributing the data.

Recommended attribution:

> Hofmann, H. (1994). Statlog (German Credit Data) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77.

Action taken in this repository:

- Added dataset attribution in `NOTICE.md`.

## Package name and upstream relationship

The Python import name remains `scorecardpy` for compatibility with existing user code.

The repository and documentation clearly mark this as an adapted version, not the official upstream project. If publishing to a package index, use a distinct distribution name to avoid confusion with the official `scorecardpy` package.

## Remaining caution

For internal use, the current MIT license preservation and dataset attribution are usually sufficient.

For public release or commercial redistribution, review the exact provenance of `data/germancredit.csv` and confirm whether any organization-specific policy requires additional attribution text for CC BY 4.0 datasets.

