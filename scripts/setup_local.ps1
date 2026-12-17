# Локальное окружение на Windows.
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup_local.ps1
#
# Что делает:
#   1. venv в профиле пользователя — путь без кириллицы и пробелов (pyspark запускает JVM через
#      spark-submit.cmd, а cmd ломается на таких путях);
#   2. зависимости из requirements.txt;
#   3. если Java нет — portable Temurin JDK 21 в ~/.jdks (контрольная сумма проверяется) и
#      JAVA_HOME записывается в .env (в git не попадает).
#
# Для запуска самого Spark на Windows нужен ещё winutils.exe — сторонняя сборка Hadoop, официальных
# бинарников нет. Поэтому рекомендуемый способ на Windows — Docker: скрипт печатает команды в конце.
param(
    [string]$VenvDir = "$env:USERPROFILE\.venvs\clicksentry",
    [string]$JdkDir = "$env:USERPROFILE\.jdks\clicksentry-temurin-21",
    [string]$Python = "python"
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot

if ($VenvDir -match '[^\x00-\x7F]|\s') { throw "Путь venv содержит кириллицу или пробелы: $VenvDir" }
if (-not (Test-Path "$VenvDir\Scripts\python.exe")) {
    & $Python -m venv $VenvDir
}
$venvPython = "$VenvDir\Scripts\python.exe"
& $venvPython -m pip install --quiet --disable-pip-version-check -r "$repo\requirements.txt"

$javaHome = $env:JAVA_HOME
if (-not $javaHome -or -not (Test-Path "$javaHome\bin\java.exe")) {
    $javaHome = "$JdkDir\jdk"
}
if (-not (Test-Path "$javaHome\bin\java.exe")) {
    Write-Host "Java не найдена — скачиваем Temurin JDK 21 в $JdkDir"
    $meta = Invoke-RestMethod "https://api.adoptium.net/v3/assets/latest/21/hotspot?architecture=x64&image_type=jdk&os=windows&vendor=eclipse"
    $package = $meta[0].binary.package
    New-Item -ItemType Directory -Force -Path $JdkDir | Out-Null
    $zip = Join-Path $JdkDir "jdk.zip"
    Invoke-WebRequest -Uri $package.link -OutFile $zip
    $actual = (Get-FileHash -Algorithm SHA256 $zip).Hash.ToLower()
    if ($actual -ne $package.checksum) { Remove-Item $zip; throw "Контрольная сумма JDK не совпала" }
    Expand-Archive -Path $zip -DestinationPath $JdkDir -Force
    Remove-Item $zip
    $extracted = Get-ChildItem -Directory $JdkDir | Select-Object -First 1
    Rename-Item $extracted.FullName "jdk"
    $javaHome = "$JdkDir\jdk"
}

$envPath = Join-Path $repo ".env"
$lines = @()
if (Test-Path $envPath) { $lines = Get-Content $envPath -Encoding UTF8 | Where-Object { $_ -notmatch '^JAVA_HOME=' } }
$lines += "JAVA_HOME=$javaHome"
Set-Content -Path $envPath -Value $lines -Encoding UTF8
Write-Host "JAVA_HOME=$javaHome записан в .env"

Write-Host ""
Write-Host "Дальше — запуск в Docker (Spark на Windows без winutils не работает):"
Write-Host "  bash scripts/docker_run.sh python -m src.pipeline --profile local --list-steps"
Write-Host "  bash scripts/docker_run.sh python -m src.pipeline --profile local --steps all"
