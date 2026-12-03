# HW3 position control (W3)

`hw3_position_control_colab.ipynb` runs the Short Adjacent condition with Qwen2.5-1.5B-Instruct on a
Google Colab Tesla T4: the Middle input with its last neutral background block removed, so that the
donor keeps its absolute token positions while the distance to the question and the input length
shrink. It runs 1,728 inputs per task (Salary and Founding Year) and reuses the 96 base examples and
2,000 bootstrap draws of each original task.

Open the notebook in Colab, select a T4 GPU, and choose Run all. The code, inputs, and the HW2
outputs needed for the comparison are embedded and checked by SHA-256. The output archive is
`../hw3_runs/hw3_w3_short_adjacent_v1.zip`. The notebook instructions are in Korean, and the saved
notebook has its outputs cleared.

`position_control.py` is the code the notebook embeds, and `build_notebook.py` built the notebook in
the project workspace (it reads the HW2 release one level up).
