# Asks for an OpenAI key (hidden) and runs the tests with it. The key is never written to disk.
#   .\run.ps1                 small: one stock, one report. Start here.
#   .\run.ps1 -Full           three stocks at 1 and 5 rounds, three reports
#   .\run.ps1 -Only ta        just TradingAgents (or gr for gpt-researcher)
#   .\run.ps1 -Limit 1        stop each test at about 1 dollar (default 2, or 5 with -Full)
param([switch]$Full, [ValidateSet('ta', 'gr', 'both')][string]$Only = 'both', [double]$Limit = 0)
$typed = Read-Host 'Paste the OpenAI key (it stays hidden), then press Enter' -AsSecureString
$at = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($typed)
try {
    $env:SW_TEST_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($at).Trim()
    if ($Limit -le 0) { $Limit = if ($Full) { 5 } else { 2 } }
    $size = if ($Full) { 'full' } else { 'small' }
    & "$PSScriptRoot\envs\ta\Scripts\python.exe" "$PSScriptRoot\go.py" $size $Only $Limit.ToString([Globalization.CultureInfo]::InvariantCulture)
} finally {
    Remove-Item Env:SW_TEST_KEY -ErrorAction SilentlyContinue
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($at)
}
