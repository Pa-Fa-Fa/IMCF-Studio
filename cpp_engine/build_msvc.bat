@echo off
setlocal
pushd "%~dp0"
call "C:\Program Files\Microsoft Visual Studio\18\Insiders\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 (
    popd
    exit /b 1
)
cl /nologo /O2 /std:c++17 /arch:AVX2 /openmp /EHsc /I. imcf_cpp_solver.cpp /Fe:imcf_cpp_solver.exe /Fo:imcf_cpp_solver.obj
if errorlevel 1 (
    popd
    exit /b 1
)
del /q imcf_cpp_solver.obj 2>nul
echo Build succeeded: imcf_cpp_solver.exe
popd
