@echo off
cd /d G:\projects
git add .
git commit -m "Add project files"
git branch -M main
git push -u origin main
pause