## Installation
### Local system
```
virtualenv --no-download openood
source openood/bin/activate
pip install --no-index --upgrade pip
pip install -r requirements.txt
``` 

## Data Setup
### Local system
To download data and checkpoints, use the following script
```
openood_repo/scripts/download/download.sh
```
You may want to ensure that "gdown" package can be imported by python. 

---

## Run code

### Local system
To run benchmarks for each dataset change variable i in run.sh:
```
bash run.sh
``` 
To check our code check openood/postprocessors/grood_var_postprocessor.py .