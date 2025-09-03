@echo off 
setlocal

call openood\Scripts\activate
set REQUIREMENTS=requirements_openood_iid.txt

for /f "tokens=*" %%p in (%REQUIREMENTS%) do (
    echo Installing package: %%p
    pip install %%p
)

echo All packages installed successfully.