function [W, N, p0] = soal2_susun(P, s, c)
% Parameter blok Sonar (W), blok Pengendali (N), dan pose awal untuk satu skenario s dan satu konfigurasi c
A = P.arena; seg = [-A -A A -A; A -A A A; A A -A A; -A A -A -A]; B = s.boxes; if isempty(B), B = zeros(0,5); end
for k = 1:size(B,1)
    x = B(k,3)/2; y = B(k,4)/2; th = deg2rad(B(k,5)); Rz = [cos(th) -sin(th); sin(th) cos(th)];
    q = (Rz*[-x x x -x; -y -y y y])' + B(k,1:2); seg = [seg; q q([2 3 4 1],:)]; %#ok<AGROW>
end
n = size(seg,1); seg(end+1:20,4) = 0; pot = s.plants; if isempty(pot), pot = zeros(0,2); end; np = size(pot,1); pot(end+1:4,2) = 0;
son = P.sonar; son(:,3) = deg2rad(son(:,3));
W = struct('sonar', son, 'setengah_kerucut', deg2rad(12.5), 'sonar_max', P.sonar_max, 'seg', seg, 'n_seg', n, 'pot', pot, 'n_pot', np, 'r_pot', P.plant_r);
N = rmfield(c, 'name'); g = s.goals; N.n_goal = size(g,1); g(end+1:4,2) = 0; N.goals = g; N.dt = P.dt; N.t_limit = P.t_limit;
p0 = [s.start(1); s.start(2); deg2rad(s.start(3))];
end
