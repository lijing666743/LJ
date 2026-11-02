param([string]$OutputDirectory = 'D:\My_project_li\plots\agent_environment_loop_grayscale_20261029')

$ErrorActionPreference='Stop'
$diagramOutput=[IO.Path]::GetFullPath($OutputDirectory)
if (-not $diagramOutput.StartsWith('D:\My_project_li\plots\',[StringComparison]::OrdinalIgnoreCase)) {
    throw 'Output must remain inside the project plots directory.'
}
[void][IO.Directory]::CreateDirectory($diagramOutput)
$diagramLogs='D:\My_project_li\logs\agent_environment_loop_grayscale_20261029'
[void][IO.Directory]::CreateDirectory($diagramLogs)
$diagramBase=Join-Path $diagramOutput '无人机智能体与协同计算环境交互_灰度可编辑版'
$script:pageHeight=4.20
$script:edges=[Collections.Generic.List[object]]::new()
$diagramApp=$null
$diagramDoc=$null

function Set-Cell($Shape,[string]$Name,[string]$Formula) {
    $Shape.CellsU($Name).FormulaU=$Formula
}

function Set-Fonts($Shape) {
    for ($row=1;$row -le $Shape.RowCount(3);$row++) {
        Set-Cell $Shape "Char.Font[$row]" 'FONT("Times New Roman")'
        Set-Cell $Shape "Char.AsianFont[$row]" 'FONT("宋体")'
        Set-Cell $Shape "Char.ComplexScriptFont[$row]" 'FONT("Times New Roman")'
    }
}

function Format-Shape($Shape,[int]$Fill=255,[double]$Size=12) {
    Set-Cell $Shape 'FillForegnd' "RGB($Fill,$Fill,$Fill)"
    Set-Cell $Shape 'FillBkgnd' 'RGB(255,255,255)'
    Set-Cell $Shape 'FillPattern' '1'
    Set-Cell $Shape 'LineColor' 'RGB(105,105,105)'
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
    Set-Cell $Shape 'Char.Style' '0'
    Set-Cell $Shape 'Para.HorzAlign' '1'
    Set-Cell $Shape 'Para.SpLine' '-1.30'
    Set-Cell $Shape 'VerticalAlign' '1'
    foreach ($margin in @('LeftMargin','RightMargin')) { Set-Cell $Shape $margin '0.05 in' }
    foreach ($margin in @('TopMargin','BottomMargin')) { Set-Cell $Shape $margin '0.025 in' }
}

function Add-Port($Shape,[string]$X,[string]$Y) {
    if (-not $Shape.SectionExists(7,0)) { [void]$Shape.AddSection(7) }
    $row=$Shape.AddRow(7,-1,153)
    $Shape.CellsSRC(7,$row,0).FormulaU=$X
    $Shape.CellsSRC(7,$row,1).FormulaU=$Y
    foreach ($cell in @(2,3,4)) { $Shape.CellsSRC(7,$row,$cell).FormulaU='0' }
    return $row
}

function Add-Box([string]$Name,[double]$X,[double]$Top,[double]$Width,[double]$Height,
                 [string]$Text='',[int]$Fill=255,[double]$Size=12) {
    $shape=$script:diagramPage.DrawRectangle($X,$script:pageHeight-$Top-$Height,$X+$Width,$script:pageHeight-$Top)
    $shape.NameU=$Name
    $shape.Text=$Text
    Format-Shape $shape $Fill $Size
    return $shape
}

function Add-Label([string]$Name,[double]$X,[double]$Top,[double]$Width,[double]$Height,[string]$Text) {
    $shape=Add-Box $Name $X $Top $Width $Height $Text 255 11.5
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
    Set-Cell $shape 'LineColor' $(if($Dashed){'RGB(120,120,120)'}else{'RGB(65,65,65)'})
    Set-Cell $shape 'LinePattern' $(if($Dashed){'2'}else{'1'})
    Set-Cell $shape 'LineWeight' $(if($Dashed){'0.8 pt'}else{'0.9 pt'})
    Set-Cell $shape 'EndArrow' '4'
    Set-Cell $shape 'EndArrowSize' '1'
    $shape.CellsU('BeginX').GlueTo($From.CellsSRC(7,$FromPort,0))
    $shape.CellsU('EndX').GlueTo($To.CellsSRC(7,$ToPort,0))
    $script:edges.Add([ordered]@{name=$Name;from=$From.NameU;to=$To.NameU;dashed=$Dashed})
    return $shape
}

try {
    $diagramApp=New-Object -ComObject Visio.Application
    $diagramApp.Visible=$false
    $diagramApp.AlertResponse=7
    $diagramApp.ScreenUpdating=$false
    $diagramDoc=$diagramApp.Documents.Add('')
    $diagramDoc.Title='无人机智能体与协同计算环境交互（灰度可编辑版）'
    $diagramDoc.Subject='宋体与Times New Roman；原生数学下标、图形及胶合箭头'
    $diagramDoc.Creator='李静'
    $script:diagramPage=$diagramDoc.Pages.Item(1)
    $diagramPage=$script:diagramPage
    $diagramPage.NameU='Agent_Environment_Loop'
    $diagramPage.Name='智能体与环境交互'
    Set-Cell $diagramPage.PageSheet 'PageWidth' '11.1 in'
    Set-Cell $diagramPage.PageSheet 'PageHeight' '4.2 in'
    Set-Cell $diagramPage.PageSheet 'PageScale' '1 in'
    Set-Cell $diagramPage.PageSheet 'DrawingScale' '1 in'
    $canvas=Add-Box 'Canvas' 0 0 11.1 4.2 '' 255
    Set-Cell $canvas 'LinePattern' '0'

    $agent=Add-Box 'UAVAgent' 3.40 0.20 4.80 1.10 "无人机智能体`n依据局部观测历史决策" 231 12
    Set-RangeProperty $agent 0 6 2 1
    Set-RangeProperty $agent 0 6 7 14
    Set-Fonts $agent
    $agentObservationPort=Add-Port $agent '0' 'Height*0.5'
    $agentRewardPort=Add-Port $agent '0' 'Height*0.25'
    $agentActionPort=Add-Port $agent 'Width' 'Height*0.5'
    $environment=Add-Box 'CooperativeEnvironment' 3.40 2.95 4.80 1.05 "协同计算环境`n任务服务、结算与状态更新" 245 12
    Set-RangeProperty $environment 0 6 2 1
    Set-RangeProperty $environment 0 6 7 14
    Set-Fonts $environment
    $environmentObservationPort=Add-Port $environment '0' 'Height*0.25'
    $environmentRewardPort=Add-Port $environment '0' 'Height*0.75'
    $environmentActionPort=Add-Port $environment 'Width' 'Height*0.5'

    $observation=Add-Label 'NextObservationLabel' 0.50 1.64 1.50 0.80 "下一观测`noi(t+1)"
    Format-MathToken $observation 'oi(t+1)'
    $reward=Add-Label 'RewardLabel' 2.22 1.66 1.14 0.78 "奖励 rt`n（训练时）"
    Format-MathToken $reward 'rt'
    $action=Add-Label 'ActionProposalLabel' 8.45 1.65 2.20 0.82 "动作提案 ai(t)`n约束处理后执行"
    Format-MathToken $action 'ai(t)'

    [void](Add-Path 'NextObservationFeedback' @(3.40,3.7375,0.30,3.7375,0.30,0.75,3.40,0.75) $environment $environmentObservationPort $agent $agentObservationPort)
    [void](Add-Path 'RewardFeedback' @(3.40,3.2125,2.10,3.2125,2.10,1.025,3.40,1.025) $environment $environmentRewardPort $agent $agentRewardPort $true)
    [void](Add-Path 'ActionExecution' @(8.20,0.75,10.80,0.75,10.80,3.475,8.20,3.475) $agent $agentActionPort $environment $environmentActionPort)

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
        agent=$diagramPage.Shapes.ItemU('UAVAgent').Text;
        environment=$diagramPage.Shapes.ItemU('CooperativeEnvironment').Text;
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
