param([string]$OutputDirectory = 'D:\My_project_li\plots\spatiotemporal_architecture_grayscale_20261029')

$ErrorActionPreference = 'Stop'
$diagramOutput = [IO.Path]::GetFullPath($OutputDirectory)
if (-not $diagramOutput.StartsWith('D:\My_project_li\plots\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Output must remain inside the project plots directory.'
}
[void][IO.Directory]::CreateDirectory($diagramOutput)
$diagramLogs = 'D:\My_project_li\logs\spatiotemporal_architecture_grayscale_20261029'
[void][IO.Directory]::CreateDirectory($diagramLogs)
$diagramBase = Join-Path $diagramOutput '时空特征提取与卸载调度框架_灰度可编辑版'
$script:pageHeight = 5.0
$script:edges = [Collections.Generic.List[object]]::new()
$diagramApp = $null
$diagramDoc = $null

function Set-Cell($Shape, [string]$Name, [string]$Formula) {
    $Shape.CellsU($Name).FormulaU = $Formula
}

function Format-Shape($Shape, [int]$Fill = 255, [double]$FontSize = 11.5, [bool]$Bold = $false) {
    Set-Cell $Shape 'FillForegnd' "RGB($Fill,$Fill,$Fill)"
    Set-Cell $Shape 'FillBkgnd' 'RGB(255,255,255)'
    Set-Cell $Shape 'FillPattern' '1'
    Set-Cell $Shape 'LineColor' 'RGB(110,110,110)'
    Set-Cell $Shape 'LineWeight' '0.7 pt'
    Set-Cell $Shape 'LinePattern' '1'
    Set-Cell $Shape 'ShdwPattern' '0'
    Set-Cell $Shape 'BeginArrow' '0'
    Set-Cell $Shape 'EndArrow' '0'
    Set-Cell $Shape 'Char.Font' 'FONT("Times New Roman")'
    Set-Cell $Shape 'Char.AsianFont' 'FONT("宋体")'
    Set-Cell $Shape 'Char.ComplexScriptFont' 'FONT("Times New Roman")'
    Set-Cell $Shape 'Char.Color' 'RGB(25,25,25)'
    Set-Cell $Shape 'Char.Size' "$FontSize pt"
    Set-Cell $Shape 'Char.Style' $(if($Bold){'1'}else{'0'})
    Set-Cell $Shape 'Para.HorzAlign' '1'
    Set-Cell $Shape 'Para.SpLine' '-1.2'
    Set-Cell $Shape 'VerticalAlign' '1'
    foreach ($margin in @('LeftMargin','RightMargin')) { Set-Cell $Shape $margin '0.045 in' }
    foreach ($margin in @('TopMargin','BottomMargin')) { Set-Cell $Shape $margin '0.02 in' }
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
                 [string]$Text = '', [int]$Fill = 255, [double]$Size = 11.5, [bool]$Bold = $false) {
    $shape = $script:diagramPage.DrawRectangle($X,$script:pageHeight-$Top-$Height,$X+$Width,$script:pageHeight-$Top)
    $shape.NameU = $Name
    $shape.Text = $Text
    Format-Shape $shape $Fill $Size $Bold
    return $shape
}

function Add-Label([string]$Name, [double]$X, [double]$Top, [double]$Width, [double]$Height,
                   [string]$Text, [double]$Size = 11.0) {
    $shape = Add-Box $Name $X $Top $Width $Height $Text 255 $Size
    Set-Cell $shape 'FillPattern' '0'
    Set-Cell $shape 'LinePattern' '0'
    return $shape
}

function Add-Circle([string]$Name, [double]$CX, [double]$TopCenter, [double]$Radius, [int]$Fill) {
    $shape = $script:diagramPage.DrawOval($CX-$Radius,$script:pageHeight-$TopCenter-$Radius,$CX+$Radius,$script:pageHeight-$TopCenter+$Radius)
    $shape.NameU = $Name
    Format-Shape $shape $Fill
    return $shape
}

function Add-GraphEdge([string]$Name, [double]$X1, [double]$T1, [double]$X2, [double]$T2) {
    $shape = $script:diagramPage.DrawLine($X1,$script:pageHeight-$T1,$X2,$script:pageHeight-$T2)
    $shape.NameU = $Name
    Format-Shape $shape 255
    Set-Cell $shape 'FillPattern' '0'
    Set-Cell $shape 'LineColor' 'RGB(140,140,140)'
    Set-Cell $shape 'LineWeight' '0.75 pt'
    return $shape
}

function Add-Connector([string]$Name, $From, $To, [double]$StartX, [double]$EndX, [double]$TopCenter) {
    $shape = $script:diagramPage.DrawLine($StartX,$script:pageHeight-$TopCenter,$EndX,$script:pageHeight-$TopCenter)
    $shape.NameU = $Name
    Format-Shape $shape 255
    Set-Cell $shape 'FillPattern' '0'
    Set-Cell $shape 'LineColor' 'RGB(70,70,70)'
    Set-Cell $shape 'LineWeight' '0.85 pt'
    Set-Cell $shape 'EndArrow' '4'
    Set-Cell $shape 'EndArrowSize' '1'
    $shape.CellsU('BeginX').GlueTo($From.CellsSRC(7,3,0))
    $shape.CellsU('EndX').GlueTo($To.CellsSRC(7,2,0))
    $script:edges.Add([ordered]@{name=$Name;from=$From.NameU;to=$To.NameU})
    return $shape
}

function Group-Module([string]$Name, $Parts) {
    $script:diagramApp.ActiveWindow.DeselectAll()
    foreach ($part in $Parts) { $script:diagramApp.ActiveWindow.Select($part,2) }
    $group = $script:diagramApp.ActiveWindow.Selection.Group()
    $group.NameU = $Name
    Add-Ports $group
    $script:diagramApp.ActiveWindow.DeselectAll()
    return $group
}

function Add-ModuleFrame([string]$Key, [double]$X, [double]$Width, [string]$Title, $Parts) {
    $frame = Add-Box ($Key+'Frame') $X 0.20 $Width 4.60 '' 255
    Set-Cell $frame 'LineColor' 'RGB(155,155,155)'
    $Parts.Add($frame)
    $header = Add-Box ($Key+'Heading') $X 0.20 $Width 0.62 $Title 229 12.5 $true
    Set-Cell $header 'LineColor' 'RGB(155,155,155)'
    $Parts.Add($header)
}

try {
    $script:diagramApp = New-Object -ComObject Visio.Application
    $diagramApp = $script:diagramApp
    $diagramApp.Visible = $false
    $diagramApp.AlertResponse = 7
    $diagramApp.ScreenUpdating = $false
    $diagramDoc = $diagramApp.Documents.Add('')
    $diagramDoc.Title = '时空特征提取与卸载调度框架（灰度可编辑版）'
    $diagramDoc.Subject = '原生分组图形与胶合连接线；宋体与Times New Roman；白底灰度'
    $diagramDoc.Creator = '李静'
    $script:diagramPage = $diagramDoc.Pages.Item(1)
    $diagramPage = $script:diagramPage
    $diagramPage.NameU = 'Spatiotemporal_Architecture'
    $diagramPage.Name = '时空特征与调度框架'
    Set-Cell $diagramPage.PageSheet 'PageWidth' '14.8 in'
    Set-Cell $diagramPage.PageSheet 'PageHeight' '5.0 in'
    Set-Cell $diagramPage.PageSheet 'PageScale' '1 in'
    Set-Cell $diagramPage.PageSheet 'DrawingScale' '1 in'
    $canvas = Add-Box 'Canvas' 0 0 14.8 5.0 '' 255
    Set-Cell $canvas 'LinePattern' '0'

    $parts = [Collections.Generic.List[object]]::new()
    Add-ModuleFrame 'Observation' 0.20 2.80 '局部观测与历史信息' $parts
    $parts.Add((Add-Box 'LocalTaskQueue' 0.45 1.18 2.30 0.62 '本地任务与队列' 249))
    $parts.Add((Add-Box 'AvailableResources' 0.45 2.04 2.30 0.62 '可用资源与剩余能量' 245))
    $parts.Add((Add-Box 'NeighborPublicInformation' 0.45 2.90 2.30 0.62 '邻居公开信息' 241))
    $parts.Add((Add-Box 'HistoricalLinkStatistics' 0.45 3.76 2.30 0.62 '历史链路统计' 237))
    $observation = Group-Module 'ObservationModule' $parts

    $parts = [Collections.Generic.List[object]]::new()
    Add-ModuleFrame 'Topology' 3.50 2.65 '动态邻域构图' $parts
    # Six native, arrowless topology edges are drawn before the five circle nodes.
    $parts.Add((Add-GraphEdge 'GraphEdgeAB' 4.20 1.50 5.55 1.52))
    $parts.Add((Add-GraphEdge 'GraphEdgeACenter' 4.20 1.50 4.83 2.22))
    $parts.Add((Add-GraphEdge 'GraphEdgeBCenter' 5.55 1.52 4.83 2.22))
    $parts.Add((Add-GraphEdge 'GraphEdgeCCenter' 4.05 2.82 4.83 2.22))
    $parts.Add((Add-GraphEdge 'GraphEdgeDCenter' 5.43 3.12 4.83 2.22))
    $parts.Add((Add-GraphEdge 'GraphEdgeCD' 4.05 2.82 5.43 3.12))
    $parts.Add((Add-Circle 'GraphCurrent' 4.83 2.22 0.16 85))
    $parts.Add((Add-Circle 'GraphNeighborA' 4.20 1.50 0.115 255))
    $parts.Add((Add-Circle 'GraphNeighborB' 5.55 1.52 0.115 255))
    $parts.Add((Add-Circle 'GraphNeighborC' 4.05 2.82 0.115 255))
    $parts.Add((Add-Circle 'GraphNeighborD' 5.43 3.12 0.115 255))
    $parts.Add((Add-Label 'TopologyExplanation' 3.66 3.56 2.33 0.62 "基于有效邻居关系`n构建时变拓扑图" 10.5))
    $parts.Add((Add-Circle 'LegendCurrentSymbol' 3.80 4.43 0.045 85))
    $parts.Add((Add-Label 'LegendCurrentText' 3.88 4.28 1.12 0.30 '当前无人机' 10.5))
    $parts.Add((Add-Circle 'LegendNeighborSymbol' 5.11 4.43 0.045 255))
    $parts.Add((Add-Label 'LegendNeighborText' 5.19 4.28 0.87 0.30 '邻居节点' 10.5))
    $topology = Group-Module 'TopologyModule' $parts

    $parts = [Collections.Generic.List[object]]::new()
    Add-ModuleFrame 'Feature' 6.65 4.35 '时空特征提取' $parts
    $parts.Add((Add-Label 'SpatialTemporalModeling' 6.86 1.02 3.93 0.37 '空间聚合与时序建模' 11.5))
    $gat = Add-Box 'GATv2Block' 6.98 1.80 1.55 1.12 "GATv2`n邻域信息聚合" 244 12
    Add-Ports $gat
    $parts.Add($gat)
    $gru = Add-Box 'GRUBlock' 9.15 1.80 1.55 1.12 "GRU`n时序信息建模" 233 12
    Add-Ports $gru
    $parts.Add($gru)
    $parts.Add((Add-Connector 'GATv2ToGRU' $gat $gru 8.53 9.15 2.36))
    $parts.Add((Add-Label 'RepresentationExplanation' 6.86 3.47 3.93 0.78 "融合邻域关联与历史变化`n构建面向任务决策的时空表征" 11.5))
    $features = Group-Module 'FeatureModule' $parts

    $parts = [Collections.Generic.List[object]]::new()
    Add-ModuleFrame 'Scheduling' 11.50 3.10 '卸载与资源调度' $parts
    $parts.Add((Add-Box 'OffloadingSelection' 11.95 1.25 2.20 0.62 '卸载选择' 245))
    $parts.Add((Add-Box 'CommunicationScheduling' 11.95 2.37 2.20 0.62 '通信调度' 237))
    $parts.Add((Add-Box 'ComputationScheduling' 11.95 3.49 2.20 0.62 '计算调度' 229))
    $scheduling = Group-Module 'SchedulingModule' $parts

    [void](Add-Connector 'ObservationToTopology' $observation $topology 3.00 3.50 2.50)
    [void](Add-Connector 'TopologyToFeatures' $topology $features 6.15 6.65 2.50)
    [void](Add-Connector 'FeaturesToScheduling' $features $scheduling 11.00 11.50 2.50)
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
    $groups = [ordered]@{}
    foreach ($name in @('ObservationModule','TopologyModule','FeatureModule','SchedulingModule')) {
        $groups[$name] = $diagramPage.Shapes.ItemU($name).Shapes.Count
    }
    $readback = [ordered]@{
        application='Microsoft Visio';version=$diagramApp.Version;reopened=$true;
        pages=$diagramDoc.Pages.Count;page_shapes=$diagramPage.Shapes.Count;page_connections=$diagramPage.Connects.Count;
        groups=$groups;edges=$script:edges;output=$diagramBase+'.vsdx'
    }
    $readback | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $diagramLogs 'visio_readback.json') -Encoding utf8
    $diagramDoc.Close()
    $diagramDoc = $null
    [ordered]@{vsdx=$diagramBase+'.vsdx';preview=$diagramBase+'.png';page_shapes=$shapeCount;page_connections=$connectCount;reopened=$true} | ConvertTo-Json
}
finally {
    if ($null -ne $diagramDoc) { $diagramDoc.Saved=$true; $diagramDoc.Close() }
    if ($null -ne $diagramApp) { $diagramApp.Quit(); [void][Runtime.InteropServices.Marshal]::ReleaseComObject($diagramApp) }
}
