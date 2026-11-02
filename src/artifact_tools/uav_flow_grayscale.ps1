param(
    [string]$OutputDirectory = 'D:\My_project_li\plots\uav_service_flow_grayscale_20261029'
)

$ErrorActionPreference = 'Stop'
$diagramRoot = [IO.Path]::GetFullPath($OutputDirectory)
if (-not $diagramRoot.StartsWith('D:\My_project_li\plots\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'The diagram output must remain inside the project plots directory.'
}
[void][IO.Directory]::CreateDirectory($diagramRoot)
$diagramLogRoot = 'D:\My_project_li\logs\uav_service_flow_grayscale_20261029'
[void][IO.Directory]::CreateDirectory($diagramLogRoot)
$diagramBase = Join-Path $diagramRoot '多无人机协同卸载与服务流程_灰度可编辑版'
$diagramApp = $null
$diagramDoc = $null
$script:pageHeight = 11.7
$script:nodeRegistry = [ordered]@{}
$script:edgeRegistry = [Collections.Generic.List[object]]::new()

function Set-Cell($Shape, [string]$Name, [string]$Formula) {
    $Shape.CellsU($Name).FormulaU = $Formula
}

function Set-Appearance($Shape, [int]$Fill = 255, [int]$Stroke = 100, [double]$Weight = 0.7) {
    Set-Cell $Shape 'FillForegnd' "RGB($Fill,$Fill,$Fill)"
    Set-Cell $Shape 'FillBkgnd' 'RGB(255,255,255)'
    Set-Cell $Shape 'FillPattern' '1'
    Set-Cell $Shape 'LineColor' "RGB($Stroke,$Stroke,$Stroke)"
    Set-Cell $Shape 'LineWeight' "$Weight pt"
    Set-Cell $Shape 'LinePattern' '1'
    Set-Cell $Shape 'ShdwPattern' '0'
    Set-Cell $Shape 'BeginArrow' '0'
    Set-Cell $Shape 'EndArrow' '0'
}

function Set-Text($Shape, [string]$Text, [double]$Size = 11, [bool]$Bold = $false, [int]$Align = 1) {
    $Shape.Text = $Text
    Set-Cell $Shape 'Char.Font' 'FONT("Times New Roman")'
    Set-Cell $Shape 'Char.AsianFont' 'FONT("宋体")'
    Set-Cell $Shape 'Char.ComplexScriptFont' 'FONT("Times New Roman")'
    Set-Cell $Shape 'Char.Size' "$Size pt"
    Set-Cell $Shape 'Char.Color' 'RGB(35,35,35)'
    Set-Cell $Shape 'Char.Style' $(if ($Bold) { '1' } else { '0' })
    Set-Cell $Shape 'Para.HorzAlign' "$Align"
    Set-Cell $Shape 'Para.SpLine' '-1.12'
    Set-Cell $Shape 'VerticalAlign' '1'
    foreach ($margin in @('LeftMargin','RightMargin')) { Set-Cell $Shape $margin '0.06 in' }
    foreach ($margin in @('TopMargin','BottomMargin')) { Set-Cell $Shape $margin '0.025 in' }
}

function Add-Ports($Shape) {
    if (-not $Shape.SectionExists(7, 0)) { [void]$Shape.AddSection(7) }
    $positions = @(
        @('Width*0.5','Height'), @('Width*0.5','0'),
        @('0','Height*0.5'), @('Width','Height*0.5'),
        @('Width*0.13','Height'), @('Width*0.53','Height'), @('Width*0.88','Height')
    )
    foreach ($position in $positions) {
        $row = $Shape.AddRow(7, -1, 153)
        $Shape.CellsSRC(7,$row,0).FormulaU = $position[0]
        $Shape.CellsSRC(7,$row,1).FormulaU = $position[1]
        $Shape.CellsSRC(7,$row,2).FormulaU = '0'
        $Shape.CellsSRC(7,$row,3).FormulaU = '0'
        $Shape.CellsSRC(7,$row,4).FormulaU = '0'
    }
}

function Add-Box([string]$Key, [double]$X, [double]$Top, [double]$W, [double]$H,
                 [string]$Text = '', [int]$Fill = 255, [double]$FontSize = 11,
                 [bool]$Bold = $false, [int]$Stroke = 100, [bool]$Ports = $true) {
    $shape = $script:diagramPage.DrawRectangle($X, $script:pageHeight-$Top-$H, $X+$W, $script:pageHeight-$Top)
    $shape.NameU = $Key
    Set-Appearance $shape $Fill $Stroke
    Set-Text $shape $Text $FontSize $Bold
    if ($Ports) { Add-Ports $shape }
    $script:nodeRegistry[$Key] = [ordered]@{id=$shape.ID; text=$Text; x=$X; top=$Top; width=$W; height=$H}
    return $shape
}

function Add-Label([string]$Key, [double]$X, [double]$Top, [double]$W, [double]$H,
                   [string]$Text, [double]$Size = 11, [bool]$Bold = $false, [int]$Align = 1) {
    $shape = Add-Box $Key $X $Top $W $H $Text 255 $Size $Bold 255 $false
    Set-Cell $shape 'LinePattern' '0'
    Set-Cell $shape 'FillPattern' '0'
    Set-Cell $shape 'Para.HorzAlign' "$Align"
    return $shape
}

function Add-Path([string]$Key, [double[]]$Points, $From = $null, [int]$FromPort = 1,
                  $To = $null, [int]$ToPort = 0, [bool]$Dashed = $false, [bool]$Both = $false,
                  [bool]$Arrow = $true) {
    $nativePoints = [double[]]::new($Points.Length)
    for ($idx=0; $idx -lt $Points.Length; $idx+=2) {
        $nativePoints[$idx] = $Points[$idx]
        $nativePoints[$idx+1] = $script:pageHeight-$Points[$idx+1]
    }
    $shape = $script:diagramPage.DrawPolyline($nativePoints, 8)
    $shape.NameU = $Key
    Set-Appearance $shape 255 85 0.75
    Set-Cell $shape 'FillPattern' '0'
    Set-Cell $shape 'EndArrow' $(if ($Arrow) { '4' } else { '0' })
    Set-Cell $shape 'EndArrowSize' '1'
    if ($Both) { Set-Cell $shape 'BeginArrow' '4'; Set-Cell $shape 'BeginArrowSize' '1' }
    if ($Dashed) { Set-Cell $shape 'LinePattern' '2'; Set-Cell $shape 'LineColor' 'RGB(130,130,130)' }
    if ($null -ne $From) { $shape.CellsU('BeginX').GlueTo($From.CellsSRC(7,$FromPort,0)) }
    if ($null -ne $To) { $shape.CellsU('EndX').GlueTo($To.CellsSRC(7,$ToPort,0)) }
    $script:edgeRegistry.Add([ordered]@{
        id=$shape.ID; name=$Key; from=$(if($From){$From.NameU}else{''});
        to=$(if($To){$To.NameU}else{''}); dashed=$Dashed; bidirectional=$Both
    })
    return $shape
}

function Add-Drone([string]$Key, [double]$CX, [double]$Top, [int]$Shade) {
    $pieces = [Collections.Generic.List[object]]::new()
    foreach ($side in @(-1,1)) {
        foreach ($vertical in @(-1,1)) {
            $rx = $CX + $side*0.31
            $ry = $Top + $vertical*0.12
            $arm = $script:diagramPage.DrawLine($CX, $script:pageHeight-$Top, $rx, $script:pageHeight-$ry)
            Set-Appearance $arm 255 75 2.2
            $pieces.Add($arm)
            $rotor = $script:diagramPage.DrawOval($rx-0.19,$script:pageHeight-$ry-0.045,$rx+0.19,$script:pageHeight-$ry+0.045)
            Set-Appearance $rotor 240 65 0.65
            $pieces.Add($rotor)
            $hub = $script:diagramPage.DrawOval($rx-0.045,$script:pageHeight-$ry-0.05,$rx+0.045,$script:pageHeight-$ry+0.05)
            Set-Appearance $hub $Shade 65 0.65
            $pieces.Add($hub)
        }
    }
    $body = $script:diagramPage.DrawOval($CX-0.145,$script:pageHeight-$Top-0.20,$CX+0.145,$script:pageHeight-$Top+0.18)
    Set-Appearance $body $Shade 65 0.8
    $pieces.Add($body)
    $script:diagramApp.ActiveWindow.DeselectAll()
    foreach ($piece in $pieces) { $script:diagramApp.ActiveWindow.Select($piece,2) }
    $group = $script:diagramApp.ActiveWindow.Selection.Group()
    $group.NameU = $Key
    $script:diagramApp.ActiveWindow.DeselectAll()
    return $group
}

try {
    $script:diagramApp = New-Object -ComObject Visio.Application
    $diagramApp = $script:diagramApp
    $diagramApp.Visible = $false
    $diagramApp.AlertResponse = 7
    $diagramApp.ScreenUpdating = $false
    $diagramDoc = $diagramApp.Documents.Add('')
    $diagramDoc.Title = '多无人机协同卸载与服务流程（灰度可编辑版）'
    $diagramDoc.Subject = '宋体与Times New Roman；原生Visio图形、文字及连接线'
    $diagramDoc.Creator = '李静'
    $script:diagramPage = $diagramDoc.Pages.Item(1)
    $diagramPage = $script:diagramPage
    $diagramPage.NameU = 'UAV_Service_Flow'
    $diagramPage.Name = '协同卸载与服务流程'
    Set-Cell $diagramPage.PageSheet 'PageWidth' '15.6 in'
    Set-Cell $diagramPage.PageSheet 'PageHeight' '11.7 in'
    Set-Cell $diagramPage.PageSheet 'PageScale' '1 in'
    Set-Cell $diagramPage.PageSheet 'DrawingScale' '1 in'

    # White canvas keeps Visio's transparent export and page appearance consistent.
    $canvas = Add-Box 'Canvas' 0 0 15.6 11.7 '' 255 11 $false 255 $false
    Set-Cell $canvas 'LinePattern' '0'
    [void](Add-Label 'SceneHeading' 0.35 0.20 3.0 0.34 '多无人机协同卸载场景' 13 $true 0)
    [void](Add-Label 'TopologyNote' 4.7 0.20 6.3 0.34 '单跳 U2U 候选链路（随拓扑动态变化）' 10.5)
    # Restrained, schematic, native vector quadcopters; source and candidate roles use gray only.
    [void](Add-Drone 'Drone_UAV1' 2.0 1.04 120)
    [void](Add-Drone 'Drone_UAV2' 6.0 1.04 175)
    [void](Add-Drone 'Drone_UAV3' 9.6 1.04 145)
    [void](Add-Drone 'Drone_UAV4' 13.2 1.04 195)
    [void](Add-Path 'PeerLink12' @(2.6,1.04,5.4,1.04) $null 0 $null 0 $true $true)
    [void](Add-Path 'PeerLink23' @(6.6,1.04,9.0,1.04) $null 0 $null 0 $true $true)
    [void](Add-Path 'PeerLink34' @(10.2,1.04,12.6,1.04) $null 0 $null 0 $true $true)
    [void](Add-Path 'PeerLink13' @(2.55,0.86,5.0,0.64,9.1,0.86) $null 0 $null 0 $true $true)
    foreach ($uav in @(@('UAV1',2.0,'源无人机', '均衡型'),@('UAV2',6.0,'候选无人机','资源受限型'),
                       @('UAV3',9.6,'候选无人机','算力较强型'),@('UAV4',13.2,'候选无人机','能量受限型'))) {
        $cx = [double]$uav[1]
        [void](Add-Label ($uav[0]+'_ID') ($cx-1) 1.34 2.0 0.30 $uav[0] 12 $true)
        $role = if ($uav[0] -eq 'UAV1') { "源无人机`n（本次任务到达）" } else { "候选无人机`n（可作为协作节点）" }
        [void](Add-Box ($uav[0]+'_Role') ($cx-1.15) 1.72 2.30 0.57 $role 248 11 $false 130 $false)
        [void](Add-Label ($uav[0]+'_Type') ($cx-1.15) 2.32 2.3 0.28 $uav[3] 10.5)
    }
    [void](Add-Path 'SceneDivider' @(0.2,2.78,15.4,2.78) $null 0 $null 0 $false $false $false)

    # The main workflow and the state sidebar retain the original three-region layout.
    [void](Add-Box 'WorkflowPanel' 0.20 2.96 10.40 8.54 '' 255 11 $false 165 $false)
    [void](Add-Box 'WorkflowTitleBand' 0.20 2.96 10.40 0.48 '' 229 11 $false 165 $false)
    [void](Add-Label 'WorkflowTitle' 0.37 3.02 10.06 0.34 '协同卸载与服务流程（以 UAV1 的一次任务为例）' 12.5 $true 0)
    [void](Add-Box 'StatePanel' 10.86 2.96 4.54 8.54 '' 255 11 $false 165 $false)
    [void](Add-Box 'StateTitleBand' 10.86 2.96 4.54 0.48 '' 229 11 $false 165 $false)
    [void](Add-Label 'StateTitle' 11.03 3.02 4.20 0.34 '任务状态与结局' 12.5 $true 0)

    $arrival = Add-Box 'TaskArrival' 3.75 3.69 3.90 0.64 "任务到达（槽末）`n新任务加入 UAV1 的未绑定队列" 247 11
    $observe = Add-Box 'LocalObservation' 3.25 4.61 4.90 0.72 "获取节点观测信息（下一时隙）`n本地队列、剩余能量、邻居资源摘要、历史链路 / CSI" 247 10.5
    $choicePoints = [double[]]@(3.25,($script:pageHeight-6.125),5.70,($script:pageHeight-5.65),8.15,($script:pageHeight-6.125),5.70,($script:pageHeight-6.60),3.25,($script:pageHeight-6.125))
    $choice = $diagramPage.DrawPolyline($choicePoints,0)
    $choice.NameU = 'ExecutionChoice'
    Set-Appearance $choice 236 90 0.85
    Set-Text $choice "选择任务执行位置`nLocal / Remote / Defer" 11
    Add-Ports $choice
    $script:nodeRegistry['ExecutionChoice'] = [ordered]@{id=$choice.ID;text=$choice.Text;x=3.25;top=5.65;width=4.9;height=0.95}

    [void](Add-Box 'LocalBranchContainer' 0.48 6.92 2.72 3.84 '' 246 11 $false 215 $false)
    [void](Add-Box 'RemoteBranchContainer' 3.68 6.92 4.04 3.84 '' 238 11 $false 205 $false)
    [void](Add-Label 'LocalBranchLabel' 0.51 6.40 2.65 0.34 'Local（本地计算）' 11 $true)
    [void](Add-Label 'RemoteBranchLabel' 4.08 6.60 3.24 0.30 'Remote（卸载到 UAV j）' 11 $true)
    [void](Add-Label 'DeferBranchLabel' 8.04 6.40 2.44 0.34 'Defer（暂缓绑定）' 11 $true)
    $localBind = Add-Box 'BindLocal' 0.73 7.10 2.22 0.61 "绑定至本地`n（槽末生效）" 255 11
    $localCpu = Add-Box 'LocalCPU' 0.73 8.55 2.22 0.78 "本地 CPU 队列`n与计算服务" 242 11
    $localDone = Add-Box 'LocalComputeDone' 0.73 10.18 2.22 0.43 '计算完成' 224 11
    $remoteBind = Add-Box 'BindRemote' 3.96 7.10 3.48 0.55 "绑定目的无人机 j`n（槽末生效）" 255 10.5
    $tx = Add-Box 'TransmissionScheduling' 3.96 7.88 3.48 0.55 "TX 队列与无线资源调度`n（发射功率、资源块等）" 252 10.5
    $transfer = Add-Box 'WirelessTransmission' 3.96 8.65 3.48 0.55 "跨时隙无线传输`n（受距离、遮挡、干扰等影响）" 245 10.5
    $remoteCpu = Add-Box 'DestinationCPU' 3.96 9.42 3.48 0.55 '目的端 CPU 队列与计算服务' 236 10.5
    $remoteDone = Add-Box 'RemoteComputeDone' 3.96 10.18 3.48 0.43 '计算完成' 224 11
    $defer = Add-Box 'DeferDecision' 8.23 7.10 2.10 0.98 "保持未绑定`n下一时隙重新决策" 249 11
    $settle = Add-Box 'SlotSettlement' 0.48 10.98 9.85 0.52 "任务状态结算与系统更新（槽末）`n更新剩余 bit / cycle、各队列状态、无人机能量，并形成下一时隙观测" 231 10.2

    [void](Add-Path 'ArrivalToObservation' @(5.70,4.33,5.70,4.61) $arrival 1 $observe 0)
    [void](Add-Path 'ObservationToChoice' @(5.70,5.33,5.70,5.65) $observe 1 $choice 0)
    [void](Add-Path 'ChoiceToLocal' @(3.25,6.125,1.84,6.125,1.84,7.10) $choice 2 $localBind 0)
    [void](Add-Path 'ChoiceToRemote' @(5.70,6.60,5.70,7.10) $choice 1 $remoteBind 0)
    [void](Add-Path 'ChoiceToDefer' @(8.15,6.125,9.28,6.125,9.28,7.10) $choice 3 $defer 0)
    [void](Add-Path 'LocalBindToCPU' @(1.84,7.71,1.84,8.55) $localBind 1 $localCpu 0)
    [void](Add-Path 'LocalCPUToDone' @(1.84,9.33,1.84,10.18) $localCpu 1 $localDone 0)
    [void](Add-Path 'RemoteBindToTX' @(5.70,7.65,5.70,7.88) $remoteBind 1 $tx 0)
    [void](Add-Path 'TXToWireless' @(5.70,8.43,5.70,8.65) $tx 1 $transfer 0)
    [void](Add-Path 'WirelessToCPU' @(5.70,9.20,5.70,9.42) $transfer 1 $remoteCpu 0)
    [void](Add-Path 'RemoteCPUToDone' @(5.70,9.97,5.70,10.18) $remoteCpu 1 $remoteDone 0)
    [void](Add-Path 'LocalToSettlement' @(1.84,10.61,1.7605,10.98) $localDone 1 $settle 4)
    [void](Add-Path 'RemoteToSettlement' @(5.70,10.61,5.7005,10.98) $remoteDone 1 $settle 5)
    [void](Add-Path 'DeferToSettlement' @(9.28,8.08,9.28,10.72,9.148,10.72,9.148,10.98) $defer 1 $settle 6)

    [void](Add-Box 'LifecycleContainer' 11.06 3.67 4.10 4.57 '' 255 11 $false 200 $false)
    [void](Add-Box 'LifecycleHeadingBand' 11.06 3.67 4.10 0.39 '任务生命周期状态' 241 11 $true 200 $false)
    $unbound = Add-Box 'StateUnbound' 11.72 4.27 2.55 0.62 "未绑定`n（在未绑定队列中）" 250 10.5
    $bound = Add-Box 'StateBound' 11.72 5.19 2.55 0.62 "已绑定`n（本地或远程传输队列）" 246 10.5
    $inFlight = Add-Box 'StateTransmitting' 11.72 6.11 2.55 0.62 "传输中`n（仅远程任务）" 238 10.5
    $computing = Add-Box 'StateComputing' 11.72 7.03 2.55 0.78 "等待计算 / 计算中`n（本地或远程 CPU 队列）" 230 10.5
    [void](Add-Path 'UnboundToBound' @(12.995,4.89,12.995,5.19) $unbound 1 $bound 0)
    [void](Add-Path 'BoundToTransmitting' @(12.995,5.81,12.995,6.11) $bound 1 $inFlight 0)
    [void](Add-Path 'TransmittingToComputing' @(12.995,6.73,12.995,7.03) $inFlight 1 $computing 0)
    # The reference has arrowheads at both ends of its unfinished-task side path.
    # Preserve that diagram relation without inventing a new reset transition.
    [void](Add-Path 'UnfinishedStateSidePath' @(14.27,4.58,14.72,4.58,14.72,7.42,14.27,7.42) $unbound 3 $computing 3 $true $true)
    [void](Add-Label 'UnfinishedLabel' 14.77 5.65 0.26 0.74 "未`n完`n成" 10)
    $outcomeHeading = Add-Box 'OutcomeHeadingBand' 11.06 8.56 4.10 0.39 '任务结算结果' 241 11 $true 200 $true
    $onTime = Add-Box 'OutcomeOnTime' 11.08 9.44 1.26 1.12 "按时完成`n`n（计入完成数）" 244 10
    $expired = Add-Box 'OutcomeExpired' 12.50 9.44 1.26 1.12 "超时`n`n（超期未完成）" 222 9.7
    $unfinished = Add-Box 'OutcomeUnfinished' 13.92 9.44 1.26 1.12 "回合末未完成`n`n（期末仍未结束）" 235 9.7
    [void](Add-Path 'ComputingToSettlement' @(12.995,7.81,13.11,8.56) $computing 1 $outcomeHeading 0)
    [void](Add-Path 'SettlementToOnTime' @(13.11,8.95,13.11,9.18,11.71,9.18,11.71,9.44) $outcomeHeading 1 $onTime 0)
    [void](Add-Path 'SettlementToExpired' @(13.11,8.95,13.11,9.18,13.13,9.18,13.13,9.44) $outcomeHeading 1 $expired 0)
    [void](Add-Path 'SettlementToUnfinished' @(13.11,8.95,13.11,9.18,14.55,9.18,14.55,9.44) $outcomeHeading 1 $unfinished 0)

    $diagramApp.ActiveWindow.DeselectAll()
    $diagramApp.ActiveWindow.ShowGrid = $false
    $diagramApp.ActiveWindow.ShowRulers = $false
    $diagramApp.ScreenUpdating = $true
    $diagramDoc.SaveAs($diagramBase+'.vsdx')
    $diagramPage.Export($diagramBase+'.svg')
    $diagramApp.Settings.SetRasterExportResolution(3, 220.0, 220.0, 0)
    $diagramApp.Settings.RasterExportBackgroundColor = 16777215
    $diagramApp.Settings.RasterExportUseTransparencyColor = $false
    $diagramPage.Export($diagramBase+'.png')
    $pageShapeCount = $diagramPage.Shapes.Count
    $pageConnectionCount = $diagramPage.Connects.Count
    $diagramDoc.Close()
    $diagramDoc = $null

    # Reopen in Visio itself, rather than relying only on OPC/XML validation.
    $diagramDoc = $diagramApp.Documents.OpenEx($diagramBase+'.vsdx', 2+64+128)
    $diagramPage = $diagramDoc.Pages.Item(1)
    $readback = [ordered]@{
        application='Microsoft Visio'; version=$diagramApp.Version; reopened=$true;
        pages=$diagramDoc.Pages.Count; page_shapes=$diagramPage.Shapes.Count;
        connections=$diagramPage.Connects.Count;
        expected_page_shapes=$pageShapeCount; expected_connections=$pageConnectionCount;
        native_text=$diagramPage.Shapes.ItemU('TaskArrival').Text;
        latin_font=$diagramPage.Shapes.ItemU('LocalObservation').CellsU('Char.Font').FormulaU;
        asian_font=$diagramPage.Shapes.ItemU('LocalObservation').CellsU('Char.AsianFont').FormulaU;
        output=$diagramBase+'.vsdx'; nodes=$script:nodeRegistry; edges=$script:edgeRegistry
    }
    if ($readback.page_shapes -ne $pageShapeCount -or $readback.connections -ne $pageConnectionCount) {
        throw 'Visio reopen changed the shape or connection count.'
    }
    $diagramPage.Export($diagramBase+'_重开核验.png')
    $readback | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath (Join-Path $diagramLogRoot 'visio_readback.json') -Encoding utf8
    $diagramDoc.Close()
    $diagramDoc = $null
    [ordered]@{vsdx=$diagramBase+'.vsdx';preview=$diagramBase+'.png';shapes=$pageShapeCount;connections=$pageConnectionCount;reopened=$true} | ConvertTo-Json
}
finally {
    if ($null -ne $diagramDoc) { $diagramDoc.Saved=$true; $diagramDoc.Close() }
    if ($null -ne $diagramApp) { $diagramApp.Quit(); [void][Runtime.InteropServices.Marshal]::ReleaseComObject($diagramApp) }
}
