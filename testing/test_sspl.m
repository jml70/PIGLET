%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% check frequency response of penalised smoothing spline interpolation

N						= 1000;
L						= 1;
dx                      = L/N;
f_nyq                   = 0.5/dx;
f_cutoff				= .1 * f_nyq;

%% define grid
x                       = (0:N-1) * dx;
xf						= linspace(0, L, N*8);
f_range                 = (0 : N/2) / L;
n_f                     = length(f_range);

%% measure frequency response of interpolation
G               = zeros(1, n_f);
for i = 1 : n_f
    y                   = sin(2*pi*x*f_range(i));
    yi                  = sspl(x, y, xf, f_cutoff);
    G(i)                = (max(yi)-min(yi))/2;
end
G_butter                = 1 ./ sqrt( 1 + (f_range/f_cutoff).^2);

%% plot frequency response
figure(1);
clf;
loglog(f_range/f_cutoff, G, 'ko-');
hold on;
loglog(f_range/f_cutoff, G_butter, 'k--');
pbaspect([4/3 1 1]);

xlim(f_range([2 end])/f_cutoff);
ylim([1e-3 1]);
xlabel('$f/f_{c}$', 'Interpreter', 'latex', 'fontsize', 24);
ylabel('Gain', 'Interpreter', 'latex', 'fontsize', 24);
set(gca,'TickLabelInterpreter','latex','fontsize',24)