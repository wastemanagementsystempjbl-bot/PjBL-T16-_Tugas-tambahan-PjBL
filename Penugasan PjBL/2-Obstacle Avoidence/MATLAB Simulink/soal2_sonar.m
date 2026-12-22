function [pt, ada] = soal2_sonar(pose, W)
%#codegen
% Blok "Sonar" Soal 2: 16 sonar berbentuk kerucut (beberapa sinar per sensor) terhadap dinding, kotak, dan pot.
% pt : 16x2 titik rintangan di frame robot (transformasi MP1); ada : sensor yang mendeteksi
pt = zeros(16,2); ada = false(16,1);
c = cos(pose(3)); s = sin(pose(3));
for i = 1:16
    best = inf; bd = 0;
    for d = linspace(-W.setengah_kerucut, W.setengah_kerucut, 5)
        a = W.sonar(i,3) + d;
        o = [c*W.sonar(i,1) - s*W.sonar(i,2) + pose(1), s*W.sonar(i,1) + c*W.sonar(i,2) + pose(2)];
        u = [cos(pose(3) + a), sin(pose(3) + a)];
        r = inf;
        for k = 1:W.n_seg                                % sinar vs ruas garis
            p1 = W.seg(k,1:2); e = W.seg(k,3:4) - p1; den = u(1)*e(2) - u(2)*e(1);
            if abs(den) > 1e-12
                w = p1 - o; t = (w(1)*e(2) - w(2)*e(1))/den; v = (w(1)*u(2) - w(2)*u(1))/den;
                if t >= 0 && v >= 0 && v <= 1, r = min(r, t); end
            end
        end
        for k = 1:W.n_pot                                % sinar vs lingkaran
            f = o - W.pot(k,:); b = f*u'; q = b^2 - (f*f' - W.r_pot^2);
            if q >= 0 && -b - sqrt(q) >= 0, r = min(r, -b - sqrt(q)); end
        end
        if r < best, best = r; bd = d; end
    end
    if best < W.sonar_max
        a = W.sonar(i,3) + bd; ada(i) = true;
        pt(i,:) = W.sonar(i,1:2) + best*[cos(a) sin(a)];
    end
end
end
