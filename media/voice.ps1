$base=$PSScriptRoot
$lines=Get-Content -Raw "$base\voice.json"|ConvertFrom-Json;$i=0;foreach($line in $lines){$sp=New-Object -ComObject SAPI.SpVoice;$stream=New-Object -ComObject SAPI.SpFileStream; $stream.Open("$base\audio$i.wav",3,$false);$sp.AudioOutputStream=$stream;[void]$sp.Speak([string]$line);$stream.Close();$i++}
