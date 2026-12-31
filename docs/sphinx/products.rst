Products
========

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Product
     - Stars and input spectra
     - DOI
   * - Templates, **version 57** (standard)
     - 22,255 stars, 5184 inputs
     - `10.5281/zenodo.25768488 <https://doi.org/10.5281/zenodo.25768488>`_
   * - Templates with more cool giants, version 60
     - 22,600 stars, 5290 inputs
     - `10.5281/zenodo.25800489 <https://doi.org/10.5281/zenodo.25800489>`_
   * - Previous templates, version 48
     - without the hot stars added later
     - `10.5281/zenodo.24582771 <https://doi.org/10.5281/zenodo.24582771>`_
   * - Input stellar library of version 57
     - spectra, parameters and flags of the 22,255 stars
     - `10.5281/zenodo.25758539 <https://doi.org/10.5281/zenodo.25758539>`_
   * - MaStar templates with the corrected wavelength of the first pixel
     - as the original ones
     - `10.5281/zenodo.25771943 <https://doi.org/10.5281/zenodo.25771943>`_

File names
----------

``desi-<label>-<spectra>-cl-<n>.fits``

``<label>``
   ``d57ts`` (standard) or ``d57tsnowd`` (without the 216 probable white dwarfs, log g > 6). For version 60, ``d60ts`` and
   ``d60tsnowd``.
``<spectra>``
   ``obs``, means of the observed spectra, or ``mod``, means of the models fitted to the same stars.
``<n>``
   Number of templates: 4, 12, 36, 108 or 342. Version 60 also has 729, which is not recommended for general use.

We recommend the libraries with 36 templates or more. The two smallest ones mix stars of very different types.

Which one to use
----------------

- **Version 57** for general use, and in particular where hot stars contribute to the continuum. MaStar lacks the hottest stars.
- **Version 60** to test regions where cool giants may dominate the light. It fits the coolest MaStar giants as giants, but the fits are
  still poor, and it does not recover the fraction of giants in general. It describes the hot stars less well.
- **MaStar** remains a valid alternative for old populations.
- The comparison of ``obs`` with ``mod`` shows how much a result depends on the templates.
