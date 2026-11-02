param([string]$OutputDirectory = 'D:\My_project_li\plots\task_routing_flow_grayscale_20261029')

$ErrorActionPreference = 'Stop'
$diagramOutput = [IO.Path]::GetFullPath($OutputDirectory)
if (-not $diagramOutput.StartsWith('D:\My_project_li\plots\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Output must remain inside the project plots directory.'
}
[void][IO.Directory]::CreateDirectory($diagramOutput)
$diagramLogs = 'D:\My_project_li\logs\task_routing_flow_grayscale_20261029'
[void][IO.Directory]::CreateDirectory($diagramLogs)
$diagramBase = Join-Path $diagramOutput '任务路由与执行流程_灰度可编辑版'
$script:pageHeight = 7.65
$script:edges = [Collections.Generic.List[object]]::new()
$diagramApp = $null
$diagramDoc = $null

function Set-Cell($Shape, [string]$Name, [string]$Formula) {
    $Shape.CellsU($Name).FormulaU = $Formula
}

function Format-Shape($Shape, [int]$Fill, [bool]$Bold = $false) {
    Set-Cell $Shape 'FillForegnd' "RGB($Fill,$Fill,$Fill)"
    Set-Cell $Shape 'FillBkgnd' 'RGB(255,255,255)'
    Set-Cell $Shape 'FillPattern' '1'
    Set-Cell $Shape 'LineColor' 'RGB(100,100,100)'
    Set-Cell $Shape 'LineWeight' '0.75 pt'
    Set-Cell $Shape 'LinePattern' '1'
    Set-Cell $Shape 'ShdwPattern' '0'
    Set-Cell $Shape 'BeginArrow' '0'
    Set-Cell $Shape 'EndArrow' '0'
    Set-Cell $Shape 'Char.Font' 'FONT("Times New Roman")'
    Set-Cell $Shape 'Char.AsianFont' 'FONT("宋体")'
    Set-Cell $Shape 'Char.ComplexScriptFont' 'FONT("Times New Roman")'
    Set-Cell $Shape 'Char.Color' 'RGB(25,25,25)'
    Set-Cell $Shape 'Char.Size' '12 pt'
    Set-Cell $Shape 'Char.Style' $(if ($Bold) { '1' } else { '0' })
    Set-Cell $Shape 'Para.HorzAlign' '1'
    Set-Cell $Shape 'VerticalAlign' '1'
    foreach ($margin in @('LeftMargin','RightMargin','TopMargin','BottomMargin')) {
        Set-Cell $Shape $margin '0.04 in'
    }
}

function Add-Ports($Shape) {
    if (-not $Shape.SectionExists(7,0)) { [void]$Shape.AddSection(7) }
    foreach ($point in @(@('Width*0.5','Height'),@('Width*0.5','0'),@('0','Height*0.5'),@('Width','Height*0.5'))) {
        $row = $Shape.AddRow(7,-1,153)
        $Shape.CellsSRC(7,$row,0).FormulaU = $point[0]
        $Shape.CellsSRC(7,$row,1).FormulaU = $point[1]
        foreach ($cell in @(2,3,4)) { $Shape.CellsSRC(7,$row,$cell).FormulaU = '0' }
    }
}

function Add-Box([string]$Name, [double]$X, [double]$Top, [double]$Width, [double]$Height,
                 [string]$Text, [int]$Fill = 248, [bool]$Bold = $false, [bool]$Ports = $true) {
    $shape = $script:diagramPage.DrawRectangle($X,$script:pageHeight-$Top-$Height,$X+$Width,$script:pageHeight-$Top)
    $shape.NameU = $Name
    $shape.Text = $Text
    Format-Shape $shape $Fill $Bold
    if ($Ports) { Add-Ports $shape }
    return $shape
}

function Add-Connector([string]$Name, [double[]]$Points, $From, [int]$FromPort, $To, [int]$ToPort = 0) {
    $native = [double[]]::new($Points.Length)
    for ($i=0; $i -lt $Points.Length; $i+=2) {
        $native[$i]=$Points[$i]
        $native[$i+1]=$script:pageHeight-$Points[$i+1]
    }
    $shape = $script:diagramPage.DrawPolyline($native,8)
    $shape.NameU = $Name
    Format-Shape $shape 255
    Set-Cell $shape 'FillPattern' '0'
    Set-Cell $shape 'LineColor' 'RGB(80,80,80)'
    Set-Cell $shape 'LineWeight' '0.8 pt'
    Set-Cell $shape 'EndArrow' '4'
    Set-Cell $shape 'EndArrowSize' '1'
    $shape.CellsU('BeginX').GlueTo($From.CellsSRC(7,$FromPort,0))
    $shape.CellsU('EndX').GlueTo($To.CellsSRC(7,$ToPort,0))
    $script:edges.Add([ordered]@{name=$Name;from=$From.NameU;to=$To.NameU})
    return $shape
}

try {
    $diagramApp = New-Object -ComObject Visio.Application
    $diagramApp.Visible = $false
    $diagramApp.AlertResponse = 7
    $diagramApp.ScreenUpdating = $false
    $diagramDoc = $diagramApp.Documents.Add('')
    $diagramDoc.Title = '任务路由与执行流程（灰度可编辑版）'
    $diagramDoc.Subject = '原生可编辑图形；宋体与Times New Roman；纯灰度'
    $diagramDoc.Creator = '李静'
    $script:diagramPage = $diagramDoc.Pages.Item(1)
    $diagramPage = $script:diagramPage
    $diagramPage.NameU = 'Task_Routing_Flow'
    $diagramPage.Name = '任务路由与执行流程'
    Set-Cell $diagramPage.PageSheet 'PageWidth' '6.6 in'
    Set-Cell $diagramPage.PageSheet 'PageHeight' '7.65 in'
    Set-Cell $diagramPage.PageSheet 'PageScale' '1 in'
    Set-Cell $diagramPage.PageSheet 'DrawingScale' '1 in'

    $canvas = Add-Box 'Canvas' 0 0 6.6 7.65 '' 255 $false $false
    Set-Cell $canvas 'LinePattern' '0'
    $arrival = Add-Box 'TaskArrival' 2.20 0.28 2.20 0.60 '任务到达' 244 $true
    $points = [double[]]@(2.00,5.92,3.30,6.43,4.60,5.92,3.30,5.41,2.00,5.92)
    $decision = $diagramPage.DrawPolyline($points,0)
    $decision.NameU = 'RoutingDecision'
    $decision.Text = '路由决策'
    Format-Shape $decision 230 $true
    Add-Ports $decision

    $localLabel = Add-Box 'LocalBranchLabel' 0.35 1.32 1.90 0.31 '本地执行' 255 $false $false
    $remoteLabel = Add-Box 'RemoteBranchLabel' 4.35 1.32 1.90 0.31 '远端执行' 255 $false $false
    foreach ($label in @($localLabel,$remoteLabel)) {
        Set-Cell $label 'LinePattern' '0'
        Set-Cell $label 'FillPattern' '0'
        Set-Cell $label 'Char.Size' '11 pt'
    }

    $localWait = Add-Box 'LocalComputeWait' 0.35 2.60 1.90 0.60 '本地计算等待' 250
    $localCompute = Add-Box 'LocalCompute' 0.35 3.85 1.90 0.60 '本地计算' 245
    $localDone = Add-Box 'LocalComplete' 0.35 5.10 1.90 0.60 '任务完成' 219 $true
    $txWait = Add-Box 'TransmissionWait' 4.35 2.60 1.90 0.60 '传输等待' 244
    $transmit = Add-Box 'WirelessTransmission' 4.35 3.55 1.90 0.60 '无线传输' 240
    $remoteWait = Add-Box 'RemoteComputeWait' 4.35 4.50 1.90 0.60 '远端计算等待' 237
    $remoteCompute = Add-Box 'RemoteCompute' 4.35 5.45 1.90 0.60 '远端计算' 233
    $remoteDone = Add-Box 'RemoteComplete' 4.35 6.70 1.90 0.60 '任务完成' 219 $true

    [void](Add-Connector 'ArrivalToDecision' @(3.30,0.88,3.30,1.22) $arrival 1 $decision)
    [void](Add-Connector 'DecisionToLocal' @(2.00,1.73,1.30,1.73,1.30,2.60) $decision 2 $localWait)
    [void](Add-Connector 'DecisionToRemote' @(4.60,1.73,5.30,1.73,5.30,2.60) $decision 3 $txWait)
    [void](Add-Connector 'LocalWaitToCompute' @(1.30,3.20,1.30,3.85) $localWait 1 $localCompute)
    [void](Add-Connector 'LocalComputeToComplete' @(1.30,4.45,1.30,5.10) $localCompute 1 $localDone)
    [void](Add-Connector 'TransmissionWaitToWireless' @(5.30,3.20,5.30,3.55) $txWait 1 $transmit)
    [void](Add-Connector 'WirelessToRemoteWait' @(5.30,4.15,5.30,4.50) $transmit 1 $remoteWait)
    [void](Add-Connector 'RemoteWaitToCompute' @(5.30,5.10,5.30,5.45) $remoteWait 1 $remoteCompute)
    [void](Add-Connector 'RemoteComputeToComplete' @(5.30,6.05,5.30,6.70) $remoteCompute 1 $remoteDone)

    $diagramApp.ActiveWindow.DeselectAll()
    $diagramApp.ActiveWindow.ShowGrid = $false
    $diagramApp.ActiveWindow.ShowRulers = $false
    $diagramApp.ScreenUpdating = $true
    $diagramDoc.SaveAs($diagramBase+'.vsdx')
    $diagramPage.Export($diagramBase+'.svg')
    $diagramApp.Settings.SetRasterExportResolution(3,220.0,220.0,0)
    $diagramApp.Settings.RasterExportBackgroundColor = 16777215
    $diagramApp.Settings.RasterExportUseTransparencyColor = $false
    $diagramPage.Export($diagramBase+'.png')
    $shapeCount = $diagramPage.Shapes.Count
    $connectCount = $diagramPage.Connects.Count
    $diagramDoc.Close()
    $diagramDoc = $null

    $diagramDoc = $diagramApp.Documents.OpenEx($diagramBase+'.vsdx',2+64+128)
    $diagramPage = $diagramDoc.Pages.Item(1)
    if ($diagramPage.Shapes.Count -ne $shapeCount -or $diagramPage.Connects.Count -ne $connectCount) {
        throw 'Shape or connection count changed during Visio save/reopen.'
    }
    $diagramPage.Export($diagramBase+'_重开核验.png')
    $readback = [ordered]@{
        application='Microsoft Visio';version=$diagramApp.Version;reopened=$true;
        pages=$diagramDoc.Pages.Count;page_shapes=$diagramPage.Shapes.Count;connections=$diagramPage.Connects.Count;
        latin_font=$diagramPage.Shapes.ItemU('TaskArrival').CellsU('Char.Font').FormulaU;
        asian_font=$diagramPage.Shapes.ItemU('TaskArrival').CellsU('Char.AsianFont').FormulaU;
        edges=$script:edges;output=$diagramBase+'.vsdx'
    }
    $readback | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $diagramLogs 'visio_readback.json') -Encoding utf8
    $diagramDoc.Close()
    $diagramDoc = $null
    [ordered]@{vsdx=$diagramBase+'.vsdx';preview=$diagramBase+'.png';shapes=$shapeCount;connections=$connectCount;reopened=$true} | ConvertTo-Json
}
finally {
    if ($null -ne $diagramDoc) { $diagramDoc.Saved=$true; $diagramDoc.Close() }
    if ($null -ne $diagramApp) { $diagramApp.Quit(); [void][Runtime.InteropServices.Marshal]::ReleaseComObject($diagramApp) }
}
