@echo off
rem FOR THE MOCK ON THIS VM ONLY: starts the ops sidecar (Take dark, Load dark, Ops tab) with DM's Python, talking to the
rem mock's control port 127.0.0.1:15557, writes allowed. The dark host of the site file is not reachable from the VM, so
rem Take dark is expected to stop at the "building dark" step with an ssh error.
rem Leave this window open while testing; close it to stop the sidecar. Do not click inside it.
pushd "%~dp0.."
call "%~dp0find_gms_python.bat"
if not defined PY (echo DM Python not found - see vm\python_path.txt & timeout /t 15 & goto :eof)
echo Using %PY%
"%PY%" stem_ops_sidecar.py --listen tcp://127.0.0.1:15600 --receiver rx=tcp://127.0.0.1:15557 --allow-write
popd
