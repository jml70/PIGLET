function [Rij_grid, E3D, kfine] = buildDFT(obj)
    % buildDFT(obj)
    % 
    % create discrete fourier transform representation from
    % isotropic representation

    %% create wavenumber axis and grid
    N           = obj.n_kappa*2;
    fprintf('building %d x %d x %d grid\n', N*[1 1 1]);
    obj.n_DFT   = N;
    kmax        = max(obj.kappa);
    obj.k1vec   = [0:(N-1)/2, -N/2:-1]/(N/2) * kmax;
    obj.k2vec   = obj.k1vec;
    obj.k3vec   = obj.k1vec;
    % corresponding spatial grid has side length 2*pi/k_min
    L           = 2*pi/obj.k1vec(2);% largest scale of domain
    obj.domain  = [L L L];
    obj.domain_lim=[0 0 0; L L L];
    obj.x1vec   = (0:N-1)/N*L;
    obj.x2vec   = (0:N-1)/N*L;
    obj.x3vec   = (0:N-1)/N*L;

    %% sample the covariance tensor on half grid 
    fprintf('building 3D energy spectrum...\n');
    % fine grid for autocorrelation function
    Rmax        = L/2;
    rfine       = linspace(0,Rmax,20*N+1);% 10x resolution in x1 direction
    % fine grid for wavenumber
    kfine       = (0:N)/N * kmax;
    % get autocorrelation function
    [RLL,RNN]   = obj.correlation(rfine, 0, 1, 1, 'Approximate', false);
    RLL         = RLL';
    RNN         = RNN';
    Rkk         = RLL + 2*RNN;% isotropic version
    % apply positive definite mask function to ensure integrand
    % will converge
    mask        = wendland(rfine, Rmax);
    E3D         = zeros(1,N+1);
    Rkk_mask    = Rkk .* mask;
    E3D(1)      = 0;% 3D spectrum is quadratic in k to leading order
    for ik = 2 : N+1
        kr      = kfine(ik) * rfine;
        integrand= Rkk_mask .* sin(kr);
        E3D(ik) = 2 / pi * kfine(ik) * trapz(rfine.^2/2, integrand);
    end
    % sometimes, estimate goes negative, inpaint these values
    E3D(E3D<0)  = nan;
    E3D         = inpaintn(E3D);
    E3D(E3D<0)  = 0;
    
    %% construct 3D energy spectrum tensor
    fprintf('projecting onto nearest incompressible DFT\n');
    [k1m,k2m,k3m]=ndgrid(obj.k1vec, obj.k2vec, obj.k3vec);
    ksq         = k1m.^2 + k2m.^2 + k3m.^2;
    khat        = cat(4, k1m, k2m, k3m) ./ sqrt(ksq);
    Pij         = eye(3) - permute(khat, [4 5 1 2 3]) .* permute(khat, [5 4 1 2 3]);
    % use linear interpolation to find 3D spectrum at new wavenumbers
    % this should guarantee that E_k>0 because E3D>0
    E_k         = interp1(kfine, E3D, sqrt(ksq), 'linear', 0);
    E_k         = max(E_k, 0);% ensure positive definite
    amplitude   = E_k ./ (4*pi*ksq);
    Eij_four    = Pij .* shiftdim(amplitude, -2);
    Eij_sqrt    = Pij .* shiftdim(sqrt(amplitude), -2);
    % Eij(:,:,1,1,1) should be zero
    Eij_four(:,:,1,1,1) = 0; %#ok<*PROP> 
    Eij_sqrt(:,:,1,1,1) = 0;

    %% inverse transform
    Rij_grid    = ifft(ifft(ifft(Eij_four,N,5),N,4),N,3,'symmetric');
    % fix normalisation to make it have the same energy
    factor      = RLL(1) / Rij_grid(1);
    Rij_grid    = Rij_grid * factor;
    Eij_four    = Eij_four * factor;
    Eij_sqrt    = Eij_sqrt * sqrt(factor);
    % normalise Eij_four so that it corresponds to the variance of
    % Fourier coefficients when evaluated through fft() and ifft()
    Eij_four    = Eij_four * N^3;
    Eij_sqrt    = Eij_sqrt * sqrt(N^3);

    obj.Eij_four=Eij_four;
    obj.Eij_sqrt=Eij_sqrt;
end