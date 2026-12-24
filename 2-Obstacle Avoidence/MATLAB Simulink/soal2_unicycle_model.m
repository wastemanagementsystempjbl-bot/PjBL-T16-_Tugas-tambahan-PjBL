%% Soal 2 - Model robot diferensial DAN pengendalinya di Simulink vs CoppeliaSim
% Sonar -> Pengendali (go-to-goal, APF, Bug2) -> batas roda -> selip + batas percepatan putar -> unicycle -> umpan balik pose
% Parameter: matlab/parameter.json (dibaca dari scene), results/soal2_laju_putar.csv (uji laju putar).
% (1) uji model robot saja: perintah (v, w) rekaman diputar ulang, dengan dan tanpa selip
% (2) loop tertutup: target berurutan tanpa rintangan, lalu 10 skenario x {APF, APF+Bug2}
clear; clc; close all; clear soal2_pengendali
here = fileparts(mfilename('fullpath')); res = fullfile(here, '..', 'results'); addpath(here);
J = jsondecode(fileread(fullfile(here, 'parameter.json'))); P = J.soal2;
U = readtable(fullfile(res, 'soal2_laju_putar.csv')); U = U(U.v_cmd == 0, :);
R2 = struct('R', P.R, 'L', P.L, 'a', P.axle_x, 'phi', P.phi_max, 'dt', P.dt); %#ok<NASGU>
w_tab = [0; U.w_cmd]; g_tab = [1; U.w_pose./U.w_cmd];
f7 = fullfile(res, 'soal2_trace_s7_apf_bug2_coppelia.csv'); f0 = fullfile(res, 'soal2_trace_s0_go_to_goal_coppelia.csv');

% --- (1) model robot: batas percepatan putar dicocokkan pada skenario 7, diperiksa pada lintasan target berurutan
al = 1.5:0.1:8; e = arrayfun(@(a) putar_ulang(f7, P, w_tab, g_tab, a), al); [~, i] = min(e); alfa = al(i);
fprintf('percepatan putar maks = %.1f rad/s^2\n', alfa);
lab = {'skenario 7 (dicocokkan)', 'target berurutan (diperiksa)'}; F = {f7, f0};
for k = 1:2
    [a, am, af] = putar_ulang(F{k}, P, [0; 9], [1; 1], inf); [b, bm, bf, X] = putar_ulang(F{k}, P, w_tab, g_tab, alfa);
    fprintf('%s: tanpa selip RMS %.3f maks %.3f akhir %.3f m | dengan selip RMS %.3f maks %.3f akhir %.3f m\n', lab{k}, a, am, af, b, bm, bf);
    if k == 1, [~,~,~,X0] = putar_ulang(F{k}, P, [0; 9], [1; 1], inf); writematrix([X0 X], fullfile(res, 'soal2_simulink_putar_ulang_s7.csv')); end
end

% --- (2) loop tertutup
assignin('base','R2',R2); assignin('base','w_tab',w_tab); assignin('base','g_tab',g_tab); assignin('base','alfa',alfa);
cd(here); mdl = 'soal2_navigasi'; if bdIsLoaded(mdl), close_system(mdl, 0); end, sc = P.scenarios; hasil = table();
for k = 1:numel(sc)
    for m = 1:3
        if (sc(k).id == 0) ~= (m == 1), continue, end                       % konfigurasi 1 = go-to-goal, hanya untuk id 0
        [W2, N2, p0] = soal2_susun(P, sc(k), P.configs(m));
        assignin('base','W2',W2); assignin('base','N2',N2); assignin('base','p_awal',p0);
        if ~bdIsLoaded(mdl), bangun(mdl, P.dt); end
        out = sim(mdl); X = out.pose_sim.Data; t = out.pose_sim.Time; if size(X,2) ~= 3, X = squeeze(X)'; end
        dn = squeeze(out.dinding.Data); ns = squeeze(out.n_sampai.Data);
        jarak = sum(hypot(diff(X(:,1)), diff(X(:,2))));
        hasil = [hasil; table(sc(k).id, string(P.configs(m).name), ns(end) == N2.n_goal, t(end), jarak, ...
                 'VariableNames', {'skenario','algo','sukses','waktu_s','lintasan_m'})]; %#ok<AGROW>
        writematrix([t X double(dn(:))], fullfile(res, sprintf('soal2_simulink_s%d_%s.csv', sc(k).id, P.configs(m).name)));
    end
end
C = [readtable(fullfile(res, 'soal2_berurutan.csv')); readtable(fullfile(res, 'soal2_10_skenario.csv'))];
hasil.sukses_coppelia = nan(height(hasil),1); hasil.waktu_coppelia = hasil.sukses_coppelia; hasil.lintasan_coppelia = hasil.sukses_coppelia;
for k = 1:height(hasil)
    r = C(C.scenario == hasil.skenario(k) & strcmp(C.algo, hasil.algo(k)), :);
    hasil{k, {'sukses_coppelia','waktu_coppelia','lintasan_coppelia'}} = [r.success(1) r.time_s(1) r.path_m(1)];
end
disp(hasil); writetable(hasil, fullfile(res, 'soal2_simulink_10_skenario.csv'));
print(['-s' mdl], '-dpng', '-r170', fullfile(res, 'model_soal2.png'));
print(['-s' mdl '/Robot'], '-dpng', '-r170', fullfile(res, 'model_soal2_robot.png'));
save_system(mdl, fullfile(here, [mdl '.slx']));

%% ---- fungsi lokal
function [vc, wc] = batas_roda(v, w, P)
pl = (2*v - w*P.L)/(2*P.R); pr = (2*v + w*P.L)/(2*P.R); s = max(max(abs(pl), abs(pr))/P.phi_max, 1);
vc = P.R*(pl + pr)/2/s; wc = P.R*(pr - pl)/P.L/s;
end

function [e, em, ef, X] = putar_ulang(f, P, wt, gt, alfa)
T = readtable(f); a = P.axle_x; dt = P.dt; n = height(T); X = zeros(n,2); X(1,:) = [T.x(1) T.y(1)];
th = T.theta(1); c = X(1,:) + a*[cos(th) sin(th)]; wk = 0;
for k = 1:n-1
    [v, w] = batas_roda(T.v(k), T.w(k), P); w = w*interp1(wt, gt, abs(w), 'linear', 'extrap');
    wk = wk + min(max(w - wk, -alfa*dt), alfa*dt);
    c = c + v*dt*[cos(th) sin(th)]; th = th + wk*dt; X(k+1,:) = c - a*[cos(th) sin(th)];
end
d = hypot(X(:,1) - T.x, X(:,2) - T.y); e = sqrt(mean(d.^2)); em = max(d); ef = d(end);
end

function blok(mdl, nm, skrip, par, pos, dt)
add_block('simulink/User-Defined Functions/MATLAB Function', [mdl '/' nm], 'Position', pos);
ch = find(sfroot, '-isa', 'Stateflow.EMChart', 'Path', [mdl '/' nm]); ch.Script = skrip;
d = find(ch, '-isa', 'Stateflow.Data', 'Name', par); d.Scope = 'Parameter'; d.Tunable = false;
ch.ChartUpdate = 'DISCRETE'; ch.SampleTime = num2str(dt);
end

function bangun(mdl, dt)
f = [mdl '.slx']; if isfile(f), delete(f); end
new_system(mdl); open_system(mdl); L = @(a, b) add_line(mdl, a, b, 'autorouting', 'on');
blok(mdl, 'Sonar', sprintf('function [titik, ada] = fcn(pose, W2)\n%% 16 sonar kerucut terhadap dinding dan pot\ntitik = zeros(16,2); ada = false(16,1);\n[titik, ada] = soal2_sonar(pose, W2);\n'), 'W2', [60 60 170 130], dt);
blok(mdl, 'Pengendali', sprintf('function [v, w, dinding, selesai, n_sampai] = fcn(pose, titik, ada, N2)\n%% go-to-goal, APF, dan Bug2\nv = 0; w = 0; dinding = false; selesai = false; n_sampai = 0;\n[v, w, dinding, selesai, n_sampai] = soal2_pengendali(pose, titik, ada, N2);\n'), 'N2', [250 50 380 210], dt);
r = [mdl '/Robot']; add_block('simulink/Ports & Subsystems/Subsystem', r, 'Position', [480 35 590 105]);
delete_line(r, 'In1/1', 'Out1/1'); set_param([r '/In1'], 'Name', 'v', 'Position', [20 53 50 67]);
add_block('simulink/Sources/In1', [r '/w'], 'Position', [20 113 50 127]); set_param([r '/Out1'], 'Name', 'pose', 'Position', [980 83 1010 97]);
blok(r, 'Batas roda', sprintf(['function [vb, wb] = fcn(v, w, R2)\n%% kecepatan roda dibatasi phi_maks\npl = (2*v - w*R2.L)/(2*R2.R); pr = (2*v + w*R2.L)/(2*R2.R);\n' ...
     's = max(max(abs(pl), abs(pr))/R2.phi, 1);\nvb = R2.R*(pl + pr)/2/s; wb = R2.R*(pr - pl)/R2.L/s;\n']), 'R2', [100 45 200 135], dt);
add_block('simulink/Math Operations/Abs', [r '/abs'], 'Position', [240 160 270 190]);
add_block('simulink/Lookup Tables/1-D Lookup Table', [r '/Selip roda'], 'BreakpointsForDimension1', 'w_tab', 'Table', 'g_tab', 'Position', [310 155 380 195]);
add_block('simulink/Math Operations/Product', [r '/x'], 'Position', [430 100 460 140]);
add_block('simulink/Discontinuities/Rate Limiter', [r '/Batas percepatan putar'], 'RisingSlewLimit', 'alfa', 'FallingSlewLimit', '-alfa', 'SampleTimeMode', 'inherited', 'InitialCondition', '0', 'Position', [500 100 560 140]);
add_block('simulink/Discrete/Discrete-Time Integrator', [r '/int theta'], 'InitialCondition', 'p_awal(3)', 'SampleTime', num2str(dt), 'Position', [620 100 660 140]);
blok(r, 'Arah', sprintf('function [vx, vy] = fcn(v, th, R2)\nvx = v*cos(th); vy = v*sin(th);\n'), 'R2', [700 35 780 95], dt);
add_block('simulink/Discrete/Discrete-Time Integrator', [r '/int x'], 'InitialCondition', 'p_awal(1)+R2.a*cos(p_awal(3))', 'SampleTime', num2str(dt), 'Position', [810 25 845 55]);
add_block('simulink/Discrete/Discrete-Time Integrator', [r '/int y'], 'InitialCondition', 'p_awal(2)+R2.a*sin(p_awal(3))', 'SampleTime', num2str(dt), 'Position', [810 75 845 105]);
blok(r, 'Titik acuan', sprintf('function pose = fcn(x, y, th, R2)\n%% poros roda berada a meter di depan titik acuan robot\npose = [x - R2.a*cos(th); y - R2.a*sin(th); th];\n'), 'R2', [880 45 950 135], dt);
q = @(a, b) add_line(r, a, b, 'autorouting', 'on');
q('v/1','Batas roda/1'); q('w/1','Batas roda/2'); q('Batas roda/1','Arah/1'); q('Batas roda/2','x/1'); q('Batas roda/2','abs/1'); q('abs/1','Selip roda/1');
q('Selip roda/1','x/2'); q('x/1','Batas percepatan putar/1'); q('Batas percepatan putar/1','int theta/1'); q('int theta/1','Arah/2');
q('Arah/1','int x/1'); q('Arah/2','int y/1'); q('int x/1','Titik acuan/1'); q('int y/1','Titik acuan/2'); q('int theta/1','Titik acuan/3'); q('Titik acuan/1','pose/1');
ws = {'pose_sim', [680 55 750 85]; 'dinding', [480 132 550 155]; 'n_sampai', [480 240 550 263]};
for k = 1:3, add_block('simulink/Sinks/To Workspace', [mdl '/' ws{k,1}], 'VariableName', ws{k,1}, 'SaveFormat', 'Timeseries', 'Position', ws{k,2}); end
add_block('simulink/Sinks/Stop Simulation', [mdl '/selesai'], 'Position', [500 185 530 211]);
L('Robot/1','pose_sim/1'); L('Robot/1','Sonar/1'); L('Robot/1','Pengendali/1'); L('Sonar/1','Pengendali/2'); L('Sonar/2','Pengendali/3');
L('Pengendali/1','Robot/1'); L('Pengendali/2','Robot/2'); L('Pengendali/3','dinding/1'); L('Pengendali/4','selesai/1'); L('Pengendali/5','n_sampai/1');
set_param(mdl, 'Solver', 'FixedStepDiscrete', 'FixedStep', num2str(dt), 'StopTime', '130');
end
