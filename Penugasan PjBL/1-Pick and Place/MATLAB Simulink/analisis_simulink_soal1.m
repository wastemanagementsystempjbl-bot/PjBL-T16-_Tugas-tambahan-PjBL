%% ANALISIS & PEMODELAN SERVO SENDI DOBOT (SIMULINK VS COPPELIASIM) - SOAL 1
clear; clc; close all;

% 1. Baca data log dari CoppeliaSim
T_traj = readtable('log_trajektori_optimasi.csv');
T_base = readtable('log_siklus_baseline.csv');
T_opt  = readtable('log_siklus_optimasi.csv');

t = T_traj.t_s - T_traj.t_s(1);
q_cmd = [T_traj.q1_cmd_deg, T_traj.q2_cmd_deg, T_traj.q3_cmd_deg];
q_sim = [T_traj.q1_act_deg, T_traj.q2_act_deg, T_traj.q3_act_deg];

% Siapkan input sinyal referensi untuk Simulink (From Workspace)
ref_q1 = [t, q_cmd(:,1)];
ref_q2 = [t, q_cmd(:,2)];
ref_q3 = [t, q_cmd(:,3)];
t_stop = t(end);

% 2. Bangun model Simulink otomatis (model_servo_dobot.slx)
mdl = 'model_servo_dobot';
if bdIsLoaded(mdl), close_system(mdl, 0); end
if exist([mdl '.slx'], 'file'), delete([mdl '.slx']); end
new_system(mdl);
open_system(mdl);

% Parameter plant servo sendi DC (orde-2) & PID hasil penalaan
% G(s) = 1 / (J*s^2 + B*s) dengan J = 0.015, B = 0.25
Kp = 18; Ki = 0.5; Kd = 0.8;

for i = 1:3
    y0 = (i-1)*140;
    add_block('simulink/Sources/From Workspace', [mdl '/Ref_q' num2str(i)], ...
        'VariableName', ['ref_q' num2str(i)], 'Position', [30, 40+y0, 110, 70+y0]);
    add_block('simulink/Math Operations/Sum', [mdl '/Sum' num2str(i)], ...
        'Inputs', '+-', 'Position', [160, 45+y0, 180, 65+y0]);
    add_block('simulink/Continuous/PID Controller', [mdl '/PID_q' num2str(i)], ...
        'P', num2str(Kp), 'I', num2str(Ki), 'D', num2str(Kd), ...
        'Position', [230, 40+y0, 290, 70+y0]);
    add_block('simulink/Continuous/Transfer Fcn', [mdl '/Servo_q' num2str(i)], ...
        'Numerator', '[1]', 'Denominator', '[0.015 0.25 0]', ...
        'Position', [340, 40+y0, 440, 70+y0]);
    add_block('simulink/Sinks/To Workspace', [mdl '/Out_q' num2str(i)], ...
        'VariableName', ['out_q' num2str(i)], 'SaveFormat', 'Array', ...
        'Position', [510, 40+y0, 590, 70+y0]);

    add_line(mdl, ['Ref_q' num2str(i) '/1'], ['Sum' num2str(i) '/1']);
    add_line(mdl, ['Sum' num2str(i) '/1'],   ['PID_q' num2str(i) '/1']);
    add_line(mdl, ['PID_q' num2str(i) '/1'], ['Servo_q' num2str(i) '/1']);
    add_line(mdl, ['Servo_q' num2str(i) '/1'], ['Out_q' num2str(i) '/1']);
    add_line(mdl, ['Servo_q' num2str(i) '/1'], ['Sum' num2str(i) '/2'], 'autorouting', 'on');
end

set_param(mdl, 'StopTime', num2str(t_stop), 'MaxStep', '0.02');
save_system(mdl);

% 3. Jalankan simulasi Simulink
simOut = sim(mdl);
t_sl = simOut.tout;
q_sl = [
    interp1(t_sl, simOut.out_q1, t, 'linear', 'extrap'), ...
    interp1(t_sl, simOut.out_q2, t, 'linear', 'extrap'), ...
    interp1(t_sl, simOut.out_q3, t, 'linear', 'extrap')
];

% 4. Hitung RMSE Simulink vs CoppeliaSim
fprintf('=== VALIDASI SIMULINK VS COPPELIASIM ===\n');
for i = 1:3
    rmse = sqrt(mean((q_sl(:,i) - q_sim(:,i)).^2));
    fprintf('Sendi motor%d | RMSE = %.3f deg\n', i, rmse);
end

% 5. Grafik 1: Perbandingan Trajektori Sendi (Simulink vs CoppeliaSim)
fig1 = figure('Position', [100 100 900 650]);
labels = {'motor1 (Base)', 'motor2 (Bahu)', 'motor3 (Siku)'};
for i = 1:3
    subplot(3,1,i);
    plot(t, q_cmd(:,i), 'k--', 'LineWidth', 1.2); hold on;
    plot(t, q_sim(:,i), 'b-',  'LineWidth', 1.6);
    plot(t, q_sl(:,i),  'r:',  'LineWidth', 1.8);
    grid on; ylabel('Sudut (deg)');
    title(['Respons Sendi ' labels{i}]);
    if i == 1
        legend('Referensi Quintic', 'CoppeliaSim (Aktual)', 'Simulink (Model Servo)', 'Location', 'best');
    end
end
xlabel('Waktu Simulasi (s)');
saveas(fig1, 'grafik_simulink_vs_coppelia.png');

% 6. Grafik 2: Perbandingan KPI Baseline vs Optimasi (30 Siklus)
fig2 = figure('Position', [150 150 900 380]);
subplot(1,2,1);
bar([mean(T_base.waktu_siklus_s), mean(T_opt.waktu_siklus_s)], 0.5);
set(gca, 'XTickLabel', {'Baseline', 'Optimasi'});
ylabel('Waktu Siklus Rata-rata (s/balok)');
title('Perbandingan Waktu Siklus (30 Siklus)');
grid on;

subplot(1,2,2);
plot(T_base.siklus, T_base.err_xy_mm, 'bo-', 'LineWidth', 1.2); hold on;
plot(T_opt.siklus,  T_opt.err_xy_mm,  'rs-', 'LineWidth', 1.2);
yline(5.0, 'k--', 'Batas KPI (5.0 mm)', 'LineWidth', 1.2);
xlabel('Siklus ke-'); ylabel('Galat Posisi XY (mm)');
title('Akurasi Peletakan di Konveyor');
legend('Baseline', 'Optimasi', 'Location', 'best');
grid on; ylim([0 6]);
saveas(fig2, 'grafik_kpi_soal1.png');

disp('Selesai! Model Simulink dan 2 grafik PNG tersimpan di folder soal1_pick_and_place.');