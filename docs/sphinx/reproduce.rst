Reproduce the results
=====================

.. code-block:: bash

   conda env create -f environment.yml
   conda activate desi-lvm-rsp
   python -m pytest
   python -m sphinx -W -b html docs/sphinx docs/sphinx/_build/html

Notebooks
---------

``build_desi_rsp``
   Construction from the public input library, and comparison with the published files.
``validate_desi_rsp``
   Checks of the files, and results of the tests from tables.

See ``notebooks/README.md`` for the files that they need.

Scripts
-------

The scripts record the analysis as it was done. Several need the original catalogue, the spectra, the LVM-DAP, or files written by earlier steps, which are not included.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Step
     - Scripts
   * - Selection
     - ``select_catalog``, ``apply_sn_selection``, ``apply_quality_selection``, ``propose_binning``
   * - Hot stars, cool giants
     - ``select_hot_candidates``, ``select_d56``, ``select_d57``; ``select_d60``
   * - Spectra
     - ``retrieve_pilot``, ``assemble_pilot``
   * - Emission
     - ``emission_line_screen``, ``apply_emission_cut``, ``select_refill``, ``apply_refill``, ``clean_emission``, ``clean_d57``
   * - Templates
     - ``build_two_stage``, ``apply_wd_cut``, ``validate_two_stage``
   * - Fits of LVM spectra
     - ``run_mastar_test``, ``lvm_d57_test``, ``lvm_d60``, ``lvm_paper_numbers``
   * - Simulated spectra
     - ``recovery_test``, ``recovery_analysis``, ``recovery_v57``, ``recovery_compare``
   * - Each library with the other
     - ``mastar_templates_test``, ``desi_templates_test``, ``symmetric_compare``
