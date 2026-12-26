; The Windows installer, built by build.py with Inno Setup. Installs for the current user, without admin rights.
[Setup]
AppId=hammedrz.predictaboom
AppName=Predictaboom
AppVersion={#Version}
AppPublisher=hammedrz
AppPublisherURL=https://github.com/hammedrz/predictaboom
DefaultDirName={autopf}\Predictaboom
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
SetupIconFile=..\build\icon.ico
UninstallDisplayIcon={app}\predictaboom.exe
OutputDir=..\dist
OutputBaseFilename=Predictaboom-{#Version}-windows-setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Tasks]
Name: desktopicon; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked

[Files]
Source: "..\build\app\predictaboom\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\Predictaboom"; Filename: "{app}\predictaboom.exe"
Name: "{autodesktop}\Predictaboom"; Filename: "{app}\predictaboom.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\predictaboom.exe"; Description: "{cm:LaunchProgram,Predictaboom}"; Flags: nowait postinstall skipifsilent
