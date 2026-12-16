# Third-party code: dynamic GLM-HMM

`dynamic_glmhmm/` is a **git submodule**, an unmodified copy of

- repository: https://github.com/lenca56/dynamic_glmhmm
- pinned commit: `a9e54a92c94e3b912ce33482dbed9b5c4a4f83fa` (30 Mar 2026, Lenca Cuturela)
- authors: Lenca Cuturela, Jonathan Pillow and colleagues (Pillow lab, Princeton)
- paper: *Internal states emerge early during learning of a perceptual decision-making task*,
  bioRxiv 2024, https://doi.org/10.1101/2024.11.30.626182

All model code (GLM, standard / partial / dynamic GLM-HMM, EM fitting, analysis utilities) is theirs.
The repository has no licence file (as of the pinned commit); it is used here for research analysis only,
not redistributed or modified. Cite the paper wherever results from this model are shown.

Our own code lives **outside** the submodule:

- `dglmhmm_adapter.py`: builds their inputs from our trial tables (learning cohort) and calls their
  `dynamic_glmhmm.dynamic_GLMHMM` class. Anything we change or add goes here, never inside `dynamic_glmhmm/`.

Note on the pinned commit: some of their cluster scripts (`fit_cluster_dynamicGLMHMM.py`, `fit_cluster_partialGLMHMM.py`,
`fit_cluster_standardGLMHMM_all.py`, `fit_cluster_GLM_all.py`) unpack 4 values from `io_utils.get_mouse_design`, which now
returns 5 (it gained `responseTimes`), so those scripts fail as is. We do not use those scripts: the adapter calls the model class directly.

Second note: with K = 3 their partial-model M-step can return transition rows that sum to ~0.99, which their dynamic fit then rejects
(`Global P row i does not sum up to 1`, tolerance 1e-3). We renormalise the rows of the partial transition matrix before passing it to
the dynamic fit (in `dglmhmm_adapter.fit_three_stages` and `run_fits.dynamic_cv`); their code is unchanged.
