%% Soal 2 - Penalaan penguatan pengendali K1 (jarak) dan K2 (arah) dengan model Simulink loop tertutup
% v = min(v_maks, K1*rho)*cos(galat arah), w = K2*galat arah
% Tiap pasangan (K1, K2) dijalankan pada target berurutan (go-to-goal) dan 10 skenario (APF + Bug2).
% Syarat lolos: semua tuntas dan jarak aman minimum >= nilai pada penguatan awal (toleransi 5 mm).
% Yang dipilih: jumlah waktu terkecil di antara yang lolos. Pasangan terpilih lalu diuji di CoppeliaSim.
% Prasyarat: soal2_navigasi.slx (dibuat soal2_unicycle_model.m) dan matlab/parameter.json.
clear; clc; here = fileparts(mfilename('fullpath')); cd(here); res = fullfile(here, '..', 'results');
J = jsondecode(fileread('parameter.json')); P = J.soal2; sc = P.scenarios;
U = readtable(fullfile(res, 'soal2_laju_putar.csv')); U = U(U.v_cmd == 0, :);
R2 = struct('R', P.R, 'L', P.L, 'a', P.axle_x, 'phi', P.phi_max, 'dt', P.dt);
w_tab = [0; U.w_cmd]; g_tab = [1; U.w_pose./U.w_cmd]; alfa = 4.8;         % hasil identifikasi soal2_unicycle_model.m
K1 = [0.4 0.6 0.8 1.2 1.6 2.4]; K2 = [1 1.5 2 2.5 3 4]; mdl = 'soal2_navigasi';
cg = P.configs(1); cb = P.configs(3); k0 = [cb.k_rho cb.k_alpha]; n = 0; meta = zeros(0,3); in = Simulink.SimulationInput.empty;
for a = K1, for b = K2, for k = 1:numel(sc) %#ok<ALIGN>
    c = cb; if sc(k).id == 0, c = cg; end, c.k_rho = a; c.k_alpha = b;
    [W2, N2, p0] = soal2_susun(P, sc(k), c); n = n + 1; meta(n,:) = [a b k];
    q = Simulink.SimulationInput(mdl);
    v = {'R2',R2; 'w_tab',w_tab; 'g_tab',g_tab; 'alfa',alfa; 'W2',W2; 'N2',N2; 'p_awal',p0};
    for i = 1:size(v,1), q = q.setVariable(v{i,1}, v{i,2}); end
    in(n) = q;
end, end, end
fprintf('%d simulasi\n', n); tic; out = parsim(in, 'ShowProgress', 'off', 'AttachedFiles', {'soal2_pengendali.m','soal2_sonar.m'}); fprintf('selesai %.0f s\n', toc);
T = table();
for i = 1:n
    if ~isempty(out(i).ErrorMessage), error(out(i).ErrorMessage); end
    X = out(i).pose_sim.Data; if size(X,2) ~= 3, X = squeeze(X)'; end
    s = sc(meta(i,3)); [W2, ~] = soal2_susun(P, s, cb); ns = squeeze(out(i).n_sampai.Data);
    T = [T; table(meta(i,1), meta(i,2), s.id, ns(end) == size(s.goals,1), out(i).pose_sim.Time(end), sum(hypot(diff(X(:,1)), diff(X(:,2)))), ...
         jarak_aman(X, W2, cb.r_body), sum(abs(diff(unwrap(X(:,3))))), 'VariableNames', {'K1','K2','skenario','sukses','waktu_s','lintasan_m','jarak_aman_m','putar_rad'})]; %#ok<AGROW>
end
writetable(T, fullfile(res, 'soal2_penalaan_simulink.csv'));
R = table();
for a = K1, for b = K2 %#ok<ALIGN>
    q = T(T.K1 == a & T.K2 == b, :); g = q(q.skenario == 0,:); q = q(q.skenario > 0,:);
    R = [R; table(a, b, g.waktu_s, g.putar_rad, sum(q.sukses), sum(q.waktu_s), sum(q.lintasan_m), min(q.jarak_aman_m), g.sukses, ...
         'VariableNames', {'K1','K2','waktu_berurutan_s','putar_berurutan_rad','tuntas','waktu_total_s','lintasan_total_m','jarak_aman_min_m','berurutan_tuntas'})]; %#ok<AGROW>
end, end
aw = R(R.K1 == k0(1) & R.K2 == k0(2), :); R.lolos = R.tuntas == 10 & R.berurutan_tuntas & R.jarak_aman_min_m >= aw.jarak_aman_min_m - 0.005;
disp(R); q = R(R.lolos,:); [~, i] = min(q.waktu_total_s + q.waktu_berurutan_s); fprintf('AWAL\n'); disp(aw); fprintf('TERPILIH\n'); disp(q(i,:));
writetable(R, fullfile(res, 'soal2_penalaan_ringkas.csv'));

function d = jarak_aman(X, W, r)                         % badan robot didekati lingkaran berjari-jari r
d = inf;
for k = 1:W.n_seg
    p = W.seg(k,1:2); e = W.seg(k,3:4) - p; t = min(max(((X(:,1)-p(1))*e(1) + (X(:,2)-p(2))*e(2))/(e*e'), 0), 1);
    d = min(d, min(hypot(X(:,1) - p(1) - t*e(1), X(:,2) - p(2) - t*e(2))));
end
for k = 1:W.n_pot, d = min(d, min(hypot(X(:,1) - W.pot(k,1), X(:,2) - W.pot(k,2))) - W.r_pot); end
d = d - r;
end
