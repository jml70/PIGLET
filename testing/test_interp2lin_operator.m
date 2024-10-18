%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 

n_x1=200;
n_x2=100;
n_i =1000;

%% define data on random grid
f   = randn(n_x1,n_x2);
x1 = linspace(0,1,n_x1);
x2 = linspace(0,1,n_x2);

%% define random coordinates
xi = rand(2,n_i);
tic;
fi = interpn(x1, x2, f, xi(1,:), xi(2,:), 'linear');
toc;

%% define interpolation matrix
tic;
C       = interp2lin_operator(x1, x2, xi);
toc;
tic;
fi_lin  = (C * f(:)).';
toc;

%% report error
fprintf('residual error:\n');
disp(norm(fi - fi_lin));