-> python -m ensurepip --upgrade
-> python -m pip install --upgrade pip
-> pip install ipykernel jupyter
-> python -m ipykernel install --user --name=venv --display-name "Python (venv)"
uv installation
-> curl -LsSf https://astral.sh/uv/install.sh | sh
run the below commands to add virtual envs
-> uv init 
-> uv venv
-> uv add -r requirements.txt