# Builds framework.jar (needs a JDK 17+ on PATH). Run from the code/ folder:  .\build.ps1
# framework.jar finds weka.jar and the GSP package in lib/ through its manifest, and the
# manifest also adds the --add-opens flag Weka needs on recent Java versions.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$cp = "lib/weka.jar;lib/generalizedSequentialPatterns.jar"
if (Test-Path build) { Remove-Item build -Recurse -Force }
New-Item -ItemType Directory build | Out-Null

javac -encoding UTF-8 -nowarn -cp $cp -d build (Get-ChildItem src -Recurse -Filter *.java).FullName
if ($LASTEXITCODE -ne 0) { throw "compilation failed" }

@"
Main-Class: framework.Main
Class-Path: lib/weka.jar lib/generalizedSequentialPatterns.jar
Add-Opens: java.base/java.lang java.base/java.util java.base/java.text
"@ | Set-Content build/manifest.txt -Encoding ascii

jar --create --file framework.jar --manifest build/manifest.txt -C build framework
if ($LASTEXITCODE -ne 0) { throw "jar failed" }
Remove-Item build -Recurse -Force
Write-Host "Built framework.jar"
