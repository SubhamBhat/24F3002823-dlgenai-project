# Download all trained 0.74 checkpoints and final submission from V100 VM
$VM_IP = "66.172.10.138"
$PORT = "22"
$USER = "riftuser"
$DEST = "C:\Users\Subham Bhat\Downloads\dlgenai\checkpoints_074"

Write-Host "=== Downloading Checkpoints & Submission from VM ($VM_IP) ===" -ForegroundColor Cyan

# Download all checkpoints
scp -P $PORT "${USER}@${VM_IP}:~/out/*.pth" $DEST\
scp -P $PORT "${USER}@${VM_IP}:~/out/*.csv" $DEST\

Write-Host "`n=== Verifying Downloaded Files ===" -ForegroundColor Green
Get-ChildItem -Path $DEST | Select-Object Name, @{Name="Size (MB)";Expression={[math]::round($_.Length / 1MB, 2)}}, LastWriteTime | Format-Table -AutoSize
Write-Host "All checkpoints successfully downloaded to: $DEST" -ForegroundColor Cyan
