param([string]$OutputDirectory = 'D:\My_project_li\plots\ctde_framework_grayscale_20261029')

$ErrorActionPreference = 'Stop'
$diagramOutput = [IO.Path]::GetFullPath($OutputDirectory)
if (-not $diagramOutput.StartsWith('D:\My_project_li\plots\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Output must remain inside the project plots directory.'
}
[void][IO.Directory]::CreateDirectory($diagramOutput)
$diagramLogs = 'D:\My_project_li\logs\ctde_framework_grayscale_20261029'
[void][IO.Directory]::CreateDirectory($diagramLogs)
$diagramBase = Join-Path $diagramOutput '多智能体集中训练与分散执行框架_灰度可编辑版'
$script:pageHeight = 6.35
$script:edges = [Collections.Generic.List[object]]::new()
$diagramApp = $null
$diagramDoc = $null

function Set-Cell($Shape, [string]$Name, [string]$Formula) {
    $Shape.CellsU($Name).FormulaU = $Formula
}

function Set-Fonts($Shape) {
    for ($row=1; $row -le $Shape.RowCount(3); $row++) {
        Set-Cell $Shape "Char.Font[$row]" 'FONT("Times New Roman")'
        Set-Cell $Shape "Char.AsianFont[$row]" 'FONT("宋体")'
        Set-Cell $Shape "Char.ComplexScriptFont[$row]" 'FONT("Times New Roman")'
    }
}

function Format-Shape($Shape, [int]$Fill=255, [double]$Size=12, [bool]$Bold=$false) {
    Set-Cell $Shape 'FillForegnd' "RGB($Fill,$Fill,$Fill)"
    Set-Cell $Shape 'FillBkgnd' 'RGB(255,255,255)'
    Set-Cell $Shape 'FillPattern' '1'
    Set-Cell $Shape 'LineColor' 'RGB(110,110,110)'
    Set-Cell $Shape 'LinePattern' '1'
    Set-Cell $Shape 'LineWeight' '0.75 pt'
    Set-Cell $Shape 'ShdwPattern' '0'
    Set-Cell $Shape 'BeginArrow' '0'
    Set-Cell $Shape 'EndArrow' '0'
    Set-Cell $Shape 'Char.Font' 'FONT("Times New Roman")'
    Set-Cell $Shape 'Char.AsianFont' 'FONT("宋体")'
    Set-Cell $Shape 'Char.ComplexScriptFont' 'FONT("Times New Roman")'
    Set-Cell $Shape 'Char.Color' 'RGB(25,25,25)'
    Set-Cell $Shape 'Char.Size' "$Size pt"
    Set-Cell $Shape 'Char.Style' $(if($Bold){'1'}else{'0'})
    Set-Cell $Shape 'Para.HorzAlign' '1'
    Set-Cell $Shape 'Para.SpLine' '-1.2'
    Set-Cell $Shape 'VerticalAlign' '1'
    foreach ($margin in @('LeftMargin','RightMargin')) { Set-Cell $Shape $margin '0.06 in' }
    foreach ($margin in @('TopMargin','BottomMargin')) { Set-Cell $Shape $margin '0.025 in' }
}

function Add-Ports($Shape) {
    if (-not $Shape.SectionExists(7,0)) { [void]$Shape.AddSection(7) }
    foreach ($point in @(@('Width*0.5','Height'),@('Width*0.5','0'),@('0','Height*0.5'),@('Width','Height*0.5'))) {
        $row=$Shape.AddRow(7,-1,153)
        $Shape.CellsSRC(7,$row,0).FormulaU=$point[0]
        $Shape.CellsSRC(7,$row,1).FormulaU=$point[1]
        foreach ($cell in @(2,3,4)) { $Shape.CellsSRC(7,$row,$cell).FormulaU='0' }
    }
}

function Add-CustomPort($Shape, [string]$X, [string]$Y) {
    $row=$Shape.AddRow(7,-1,153)
    $Shape.CellsSRC(7,$row,0).FormulaU=$X
    $Shape.CellsSRC(7,$row,1).FormulaU=$Y
    foreach ($cell in @(2,3,4)) { $Shape.CellsSRC(7,$row,$cell).FormulaU='0' }
    return $row
}

function Add-Box([string]$Name,[double]$X,[double]$Top,[double]$Width,[double]$Height,
                 [string]$Text='',[int]$Fill=255,[double]$Size=12,[bool]$Bold=$false) {
    $shape=$script:diagramPage.DrawRectangle($X,$script:pageHeight-$Top-$Height,$X+$Width,$script:pageHeight-$Top)
    $shape.NameU=$Name
    $shape.Text=$Text
    Format-Shape $shape $Fill $Size $Bold
    return $shape
}

function Add-Label([string]$Name,[double]$X,[double]$Top,[double]$Width,[double]$Height,
                   [string]$Text,[double]$Size=11.5,[bool]$Bold=$false) {
    $shape=Add-Box $Name $X $Top $Width $Height $Text 255 $Size $Bold
    Set-Cell $shape 'LinePattern' '0'
    Set-Cell $shape 'FillPattern' '0'
    return $shape
}

function Set-RangeProperty($Shape,[int]$Begin,[int]$End,[int]$Property,[int]$Value) {
    $range=$Shape.Characters
    $range.Begin=$Begin
    $range.End=$End
    [void]$range.GetType().InvokeMember('CharProps',[Reflection.BindingFlags]::SetProperty,
        $null,$range,@([int16]$Property,[int16]$Value))
}

function Format-MathToken($Shape,[string]$Token) {
    $begin=$Shape.Text.IndexOf($Token,[StringComparison]::Ordinal)
    if ($begin -lt 0) { throw "Missing mathematical token: $Token" }
    Set-RangeProperty $Shape $begin ($begin+$Token.Length) 2 2
    Set-RangeProperty $Shape ($begin+1) ($begin+2) 4 2
    Set-Fonts $Shape
}

function Group-Module([string]$Name,$Parts) {
    $script:diagramApp.ActiveWindow.DeselectAll()
    foreach ($part in $Parts) { $script:diagramApp.ActiveWindow.Select($part,2) }
    $group=$script:diagramApp.ActiveWindow.Selection.Group()
    $group.NameU=$Name
    Add-Ports $group
    $script:diagramApp.ActiveWindow.DeselectAll()
    return $group
}

function Add-Path([string]$Name,[double[]]$Points,$From,[int]$FromPort,$To,[int]$ToPort,[bool]$Dashed=$false) {
    $native=[double[]]::new($Points.Length)
    for ($i=0;$i -lt $Points.Length;$i+=2) {
        $native[$i]=$Points[$i]
        $native[$i+1]=$script:pageHeight-$Points[$i+1]
    }
    $shape=$script:diagramPage.DrawPolyline($native,8)
    $shape.NameU=$Name
    Format-Shape $shape 255
    Set-Cell $shape 'FillPattern' '0'
    Set-Cell $shape 'LineColor' $(if($Dashed){'RGB(125,125,125)'}else{'RGB(65,65,65)'})
    Set-Cell $shape 'LinePattern' $(if($Dashed){'2'}else{'1'})
    Set-Cell $shape 'LineWeight' $(if($Dashed){'0.75 pt'}else{'0.9 pt'})
    Set-Cell $shape 'EndArrow' '4'
    Set-Cell $shape 'EndArrowSize' '1'
    $shape.CellsU('BeginX').GlueTo($From.CellsSRC(7,$FromPort,0))
    $shape.CellsU('EndX').GlueTo($To.CellsSRC(7,$ToPort,0))
    $script:edges.Add([ordered]@{name=$Name;from=$From.NameU;to=$To.NameU;dashed=$Dashed})
    return $shape
}

try {
    $script:diagramApp=New-Object -ComObject Visio.Application
    $diagramApp=$script:diagramApp
    $diagramApp.Visible=$false
    $diagramApp.AlertResponse=7
    $diagramApp.ScreenUpdating=$false
    $diagramDoc=$diagramApp.Documents.Add('')
    $diagramDoc.Title='多智能体集中训练与分散执行框架（灰度可编辑版）'
    $diagramDoc.Subject='宋体与Times New Roman；原生可编辑图形、数学下标及胶合连接线'
    $diagramDoc.Creator='李静'
    $script:diagramPage=$diagramDoc.Pages.Item(1)
    $diagramPage=$script:diagramPage
    $diagramPage.NameU='CTDE_Framework'
    $diagramPage.Name='集中训练与分散执行'
    Set-Cell $diagramPage.PageSheet 'PageWidth' '12.0 in'
    Set-Cell $diagramPage.PageSheet 'PageHeight' '6.35 in'
    Set-Cell $diagramPage.PageSheet 'PageScale' '1 in'
    Set-Cell $diagramPage.PageSheet 'DrawingScale' '1 in'
    $canvas=Add-Box 'Canvas' 0 0 12.0 6.35 '' 255
    Set-Cell $canvas 'LinePattern' '0'

    $parts=[Collections.Generic.List[object]]::new()
    $parts.Add((Add-Box 'EnvironmentFrame' 0.30 1.55 2.15 2.65 '' 245))
    $parts.Add((Add-Label 'EnvironmentTitle' 0.45 1.87 1.85 0.77 "动态异构`n无人机环境" 13 $true))
    $parts.Add((Add-Label 'EnvironmentDescription' 0.45 3.02 1.85 0.67 "任务 · 队列`n链路 · 能量" 11.5))
    $environment=Group-Module 'EnvironmentModule' $parts
    $environmentTrainingPort=Add-CustomPort $environment 'Width*0.2' '0'

    $observation=Add-Box 'LocalObservation' 3.85 0.20 5.00 0.82 "局部观测 oi(t)`n本地状态与邻居信息" 245 12
    Add-Ports $observation
    Format-MathToken $observation 'oi(t)'

    $parts=[Collections.Generic.List[object]]::new()
    $parts.Add((Add-Box 'AgentNFrame' 4.00 1.65 2.50 1.12 '' 250))
    $parts.Add((Add-Label 'AgentNTitle' 4.10 1.69 2.30 0.34 '智能体 N' 12 $true))
    $agentN=Group-Module 'AgentN' $parts
    $agentUpdatePort=Add-CustomPort $agentN 'Width' 'Height-0.20 in'
    $parts=[Collections.Generic.List[object]]::new()
    $parts.Add((Add-Box 'Agent2Frame' 4.32 2.02 2.50 1.12 '' 241))
    $parts.Add((Add-Label 'Agent2Title' 4.42 2.06 2.30 0.34 '智能体 2' 12 $true))
    $agent2=Group-Module 'Agent2' $parts
    $parts=[Collections.Generic.List[object]]::new()
    $parts.Add((Add-Box 'Agent1Frame' 4.64 2.39 2.50 1.30 '' 231))
    $parts.Add((Add-Label 'Agent1Title' 4.74 2.57 2.30 0.35 '智能体 1' 12 $true))
    $parts.Add((Add-Label 'AgentDecisionDescription' 4.76 3.14 2.26 0.32 '依据观测历史决策' 10.5))
    $agent1=Group-Module 'Agent1' $parts
    $stack=Group-Module 'AgentStack' @($agentN,$agent2,$agent1)

    $action=Add-Box 'ActionProposal' 9.15 2.02 2.50 1.20 "动作提案 ai(t)`n卸载 · 通信 · 计算" 235 12
    Add-Ports $action
    Format-MathToken $action 'ai(t)'
    [void](Add-Label 'ExecutionFeedbackLabel' 4.95 4.19 4.40 0.34 '约束处理与实际服务' 11.5)
    $training=Add-Box 'CentralizedTraining' 3.75 5.20 6.60 0.88 "集中训练`n全局状态 st · 团队奖励 rt · 交互样本" 241 11.5
    Add-Ports $training
    Set-RangeProperty $training 0 4 2 1
    Set-RangeProperty $training 0 4 7 13
    Format-MathToken $training 'st'
    Format-MathToken $training 'rt'
    [void](Add-Label 'PolicyUpdateLabel' 8.45 1.00 3.25 0.31 '策略更新（训练时）' 10.5)

    [void](Add-Path 'EnvironmentToObservation' @(2.45,2.875,3.10,2.875,3.10,0.61,3.85,0.61) $environment 3 $observation 2)
    [void](Add-Path 'ObservationToAgents' @(6.35,1.02,6.35,1.31,5.25,1.31,5.25,1.65) $observation 1 $agentN 0)
    [void](Add-Path 'AgentsToAction' @(7.14,3.04,8.12,3.04,8.12,2.62,9.15,2.62) $agent1 3 $action 2)
    [void](Add-Path 'ActionToEnvironment' @(10.40,3.22,10.40,4.65,1.375,4.65,1.375,4.20) $action 1 $environment 1)
    [void](Add-Path 'EnvironmentToTraining' @(0.73,4.20,0.73,5.64,3.75,5.64) $environment $environmentTrainingPort $training 2 $true)
    [void](Add-Path 'TrainingToAgents' @(10.35,5.64,11.80,5.64,11.80,1.40,7.60,1.40,7.60,1.85,6.50,1.85) $training 3 $agentN $agentUpdatePort $true)

    $diagramApp.ActiveWindow.DeselectAll()
    $diagramApp.ActiveWindow.ShowGrid=$false
    $diagramApp.ActiveWindow.ShowRulers=$false
    $diagramApp.ScreenUpdating=$true
    $diagramDoc.SaveAs($diagramBase+'.vsdx')
    $diagramPage.Export($diagramBase+'.svg')
    $diagramApp.Settings.SetRasterExportResolution(3,400.0,400.0,0)
    $diagramApp.Settings.RasterExportBackgroundColor=16777215
    $diagramApp.Settings.RasterExportUseTransparencyColor=$false
    $diagramPage.Export($diagramBase+'.png')
    $shapeCount=$diagramPage.Shapes.Count
    $connectCount=$diagramPage.Connects.Count
    $diagramDoc.Close()
    $diagramDoc=$null

    $diagramDoc=$diagramApp.Documents.OpenEx($diagramBase+'.vsdx',2+64+128)
    $diagramPage=$diagramDoc.Pages.Item(1)
    if ($diagramPage.Shapes.Count -ne $shapeCount -or $diagramPage.Connects.Count -ne $connectCount) {
        throw 'Shape or connection count changed during Visio save/reopen.'
    }
    $diagramPage.Export($diagramBase+'_重开核验.png')
    $readback=[ordered]@{
        application='Microsoft Visio';version=$diagramApp.Version;reopened=$true;
        pages=$diagramDoc.Pages.Count;page_shapes=$diagramPage.Shapes.Count;page_connections=$diagramPage.Connects.Count;
        observation=$diagramPage.Shapes.ItemU('LocalObservation').Text;
        action=$diagramPage.Shapes.ItemU('ActionProposal').Text;
        training=$diagramPage.Shapes.ItemU('CentralizedTraining').Text;
        edges=$script:edges;output=$diagramBase+'.vsdx'
    }
    $readback | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $diagramLogs 'visio_readback.json') -Encoding utf8
    $diagramDoc.Close()
    $diagramDoc=$null
    [ordered]@{vsdx=$diagramBase+'.vsdx';preview=$diagramBase+'.png';page_shapes=$shapeCount;page_connections=$connectCount;reopened=$true}|ConvertTo-Json
}
finally {
    if ($null -ne $diagramDoc) { $diagramDoc.Saved=$true; $diagramDoc.Close() }
    if ($null -ne $diagramApp) { $diagramApp.Quit(); [void][Runtime.InteropServices.Marshal]::ReleaseComObject($diagramApp) }
}
