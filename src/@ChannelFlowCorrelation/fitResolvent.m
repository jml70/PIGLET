function [Rij_grid, rdf_grid, rdf_yz, rdf_xx] = fitResolvent(obj, ngrid, niter, nufun, pgtol)
    % fit(solenoidal)
    %
    % fit two-point correlation function to training data using kernel
    % defined by resolvent analysis
    %
    % Input:
    %   niter       (1,1)   number of iterations used
    arguments
        obj         (1,1)   ChannelFlowCorrelation
        ngrid       (1,1)   {mustBeInteger,mustBeNonnegative}
        niter       (1,1)   {mustBeInteger,mustBeNonnegative}
        nufun       (1,1)   function_handle = @(z,k) ones(size(z)); % eddy viscosity profile
        pgtol       (1,1)   = 1e-6
    end
    n_basis         = obj.n_basis(1);
    n_x2            = obj.n_x(3);
    n_x3            = obj.n_x(4);

    %% evaluate spline basis at grid collocation points
    B0x1_grid       = obj.splinebasis(obj.x1vec, 0); % zeroth derivative (interpolant) at grid points
    B1x1_grid       = obj.splinebasis(obj.x1vec, 1); % first derivative at grid points
    B0x1_wall       = obj.splinebasis(obj.xwall, 0); % zeroth derivative at wall
    B1x1_wall       = obj.splinebasis(obj.xwall, 1); % first derivative at wall
    % augment basis to form an invertible matrix B0_xtra
    % which specifies spline coefficients in terms of end point
    % gradients and interior knot values
    x1xtra          = sort([obj.x1vec, mean(obj.x1vec([1 2])), mean(obj.x1vec([end-1,end]))]);
    B0_xtra         = obj.splinebasis(x1xtra, 0); % zeroth derivative 
    B1_xtra         = obj.splinebasis(x1xtra, 1); % first derivative
    B0_xtra3        = blkdiag(B0_xtra, B0_xtra, B0_xtra);
    B0_xtra3_inv    = full(inv(B0_xtra3));

    % integrate over knot points to formulate continuity constraint
    B1_int          = B0x1_grid(2:end,:) - B0x1_grid(1:end-1,:);
    B0_int          = zeros(obj.n_x(1)-1, obj.n_basis(1));
    for m = 1 : obj.n_x(1)-1
        xfine       = linspace(obj.x1vec(m), obj.x1vec(m+1), 21);
        Bfine       = obj.splinebasis(xfine, 0);
        B0_int(m,:) = trapz(xfine, Bfine, 1);
    end

    %% solve for pair distribution function
    % evaluate pair distribution in x2 direction and x3 direction
    % rdf_yz should be separable as rdf_yz = rdf_y .* rdf_z
    RDF_yz          = obj.RDF_yz{1}/obj.nPairsAdded;
    rdf_y_grid      = ifft(RDF_yz(:,1), [], 1, 'symmetric');
    rdf_z_grid      = ifft(RDF_yz(1,:), [], 2, 'symmetric');
    rdf_yz          = rdf_y_grid .* rdf_z_grid;
    %rdf_yz          = ifft2(RDF_yz, 'symmetric');
    
    CtC             = obj.CtC_cospectrum{1} / sqrt(obj.nPairsAdded); %sqrt(obj.nPairsAdded / 2);
    CtC3            = blkdiag(CtC, CtC, CtC);

    % find RDF in x direction
    B0B0_int        = zeros(obj.n_basis(1), obj.n_basis(1));
    xfine           = refine(obj.x1vec, 4);% refine grid 2^N times
    Bfine           = obj.splinebasis(xfine', 0);
    for i = 1 : obj.n_basis(1)
        for j = 1 : obj.n_basis(1)
            B0B0_int(i,j)=trapz(xfine, Bfine(:,i).*Bfine(:,j), 1);
        end
    end
    rdf_xx_alpha    = (B0B0_int \ obj.CtY_rdf_xx{1} / B0B0_int) / obj.nPairsAdded;
    rdf_xx_grid     = B0_xtra * rdf_xx_alpha * B0_xtra';
    [rdf_x_grid,sig]= svds(rdf_xx_grid, 1, 'largest');
    rdf_x_grid      = rdf_x_grid * sqrt(sig);
    
    %% solve for pair-density weighted cospectrum subject to wall boundary condition only
    CtY_cospectrum  = obj.CtY_cospectrum{1}; %#ok<*PROPLC> 
    % solve for cospectrum
    Ctilde_inv      = B0_xtra3 / CtC3;
    % solve for cospectrum on regular grid coefficients
    CtY_cospectrum  = reshape(CtY_cospectrum, [3*n_basis 3*n_basis n_x2 n_x3]);
    grid_cospectrum = pagemtimes(Ctilde_inv, pagemtimes(CtY_cospectrum, Ctilde_inv'));
    clear CtY_cospectrum;

    %% correct cospectrum for pair density 
    fprintf('correcting cospectrum for pair density function...\n');
    % fourier transform to physical space
    grid_covariance = ifft(ifft(grid_cospectrum, [], 3), [], 4, 'symmetric');
    % correct for pair density in x2 and x3 directions, assuming
    % separable form of weighting function
    grid_covariance = grid_covariance ./ reshape(rdf_y_grid, [1 1 n_x2 1]);
    grid_covariance = grid_covariance ./ reshape(rdf_z_grid, [1 1 1 n_x3]);
    % extract variance at x2=0,x3=0 of each component
    grid_variance       = diag(grid_covariance(:,:,1));

    %% estimate noise variance
    % noise-contaminated variance estimate from single-point statistics
    % fit Reynolds stress without boundary conditions
    obj.fitReynoldsStress(1e-14,false);
    grid_variance_noisy = obj.reynoldsStress([1;0;0]*x1xtra);
    grid_variance_noisy = [grid_variance_noisy(:,1,1); grid_variance_noisy(:,2,2); grid_variance_noisy(:,3,3)];
    mean_noise_var      = mean(grid_variance_noisy - grid_variance);
    fprintf('average noise: %g\n', mean_noise_var);
    obj.noiseVariance   = max(0, mean_noise_var);
    % fit Reynolds stress with boundary conditions
    obj.fitReynoldsStress(1e-14, true);
    
    %% improve variance estimate
    % single point statistic has better statistical confidence, but
    % is contaminated by noise. update the covariance with a (noise
    % corrected) estimate of the variance
    grid_variance_target= max(0, grid_variance_noisy - obj.noiseVariance);
    for m = 1 : size(grid_covariance,1)
        grid_covariance(m,m,1,1) = grid_variance_target(m);
    end
    % fourier transform back
    grid_cospectrum = fft(fft(grid_covariance, [], 3), [], 4);
    clear grid_covariance;

    %% find mode at k2=k3=0
    % no slip constraint constraint at wall
    P_wall          = blkdiag(B0x1_wall, B0x1_wall, B0x1_wall);
    % solenoidal constraint
    P_solenoidal    = [B1_int, 0*B0_int, 0*B0_int];
    % apply additional solenoidal constraint at wall
    P_solenoidal_w  = [B1x1_grid([1 end],:), 0*B0x1_grid([1 end],:), 0*B0x1_grid([1 end],:)];
    P_linear        = [P_wall; P_solenoidal; P_solenoidal_w].';
    % create orthogonal basis for solution on weighted regular grid
    [U,sigma,~]     = svd(full(P_linear));
    % check for linear independence of constraints
    sigma           = diag(sigma);
    n_constraint    = find(sigma > eps(sigma(1)), 1, 'last');
    P_null          = U(:,(n_constraint+1):end);
    Q00             = full(B0_xtra3) * P_null;
    n_modes         = size(Q00,2);
    % project onto nearest solution
    P00             = Q00 * pinv(Q00);
    R_k00           = P00 * grid_cospectrum(:,:,1,1) * P00';
    [Q,D]           = eig(R_k00);
    [D,order]       = sort(diag(D), 'descend');
    Q_proj_00       = Q(:,order(1:n_modes));

    %% formulate resolvent modes
    fprintf('formulating resolvent modes...\n');
    Q_proj          = cell(1, 1, n_x2, n_x3);
    ik2m            = knnsearch(obj.k2vec(:), -obj.k2vec(:), 'K', 1);
    ik3m            = knnsearch(obj.k3vec(:), -obj.k3vec(:), 'K', 1);
    for ik2p = 1 : n_x2
        for ik3p = 1 : ceil(n_x3/2)
            %% evaluate covariance matrix
            tic;
            R_k     = obj.OSSQ_lyap(x1xtra, obj.k2vec(ik2p), obj.k3vec(ik3p), ngrid, nufun);
            R_k     = conj(R_k);
            % eigenvalue decomposition to get POD modes
            R_k     = 1/2*(R_k+R_k');
            [Q,D]   = eig(R_k);
            [D,order]=sort(diag(D), 'descend');
            Q       = Q(:,order);
            % retain only n_modes
            Q_proj{1,1,ik2p,ik3p} = Q(:, 1:n_modes);
            Q_proj{1,1,ik2m(ik2p),ik3m(ik3p)} = conj(Q_proj{1,1,ik2p,ik3p});
            
            fprintf('k2=%3d, k3=%3d, took %g s\n', ik2p, ik3p, toc);
            
            continue;
            %% find nearest
            d0      = lsqCDCnonneg(Q, grid_cospectrum(:,:,ik2p,ik3p));
            R_k_near= Q*diag(d0)*Q';
            disp(norm(grid_cospectrum(:,:,ik2p,ik3p) - R_k_near, 'fro'))
            %continue;

            %% compare component by component
            Rij_resolvent=reshape(R_k, [obj.n_basis(1) 3 obj.n_basis(1) 3]);
            Rij_resolvent=permute(Rij_resolvent, [1 3 2 4]);
            Rij_fit      =reshape(grid_cospectrum(:,:,ik2p,ik3p), [obj.n_basis(1) 3 obj.n_basis(1) 3]);
            Rij_fit      =permute(Rij_fit, [1 3 2 4]);
            
            [X1,X1P]=ndgrid(x1xtra, x1xtra);
            figure(1);
            layout=tiledlayout(3,6,'TileSpacing','compact','Padding','compact');
            for i = [1 2 3]
                for j = [1 2 3]
                    %% resolvent
                    nexttile;
                    H=pcolor(X1, X1P, abs(Rij_resolvent(:,:,i,j)));
                    set(H,'edgecolor','none','facecolor','interp');
                    axis equal tight;
                    %colorbar;
                    titstr=sprintf('$\\langle \\hat{u}_%d \\hat{u}_%d\\rangle, k_x=%0.1f, k_z=%0.1f$', i, j, obj.k2vec(ik2p), obj.k3vec(ik3p));
                    title(titstr,'interpreter','latex','fontsize',20);
                    xlim([-1 0]);
                    ylim([-1 0]);
                    %% fit
                    nexttile;
                    H=pcolor(X1, X1P, abs(Rij_fit(:,:,i,j)));
                    set(H,'edgecolor','none','facecolor','interp');
                    axis equal tight;
                    %colorbar;
                    titstr=sprintf('Fit $\\langle \\hat{u}_%d \\hat{u}_%d\\rangle$', i, j);
                    title(titstr,'interpreter','latex','fontsize',20);
                    xlim([-1 0]);
                    ylim([-1 0]);
                end
            end

            %% debug plot
            figure(2);
            clf;
            subplot(1,4,1);
            imagesc(abs(grid_cospectrum(:,:,ik2p,ik3p)));
            axis equal tight;
            colorbar;

            subplot(1,4,2);
            imagesc(abs(R_k_near));
            axis equal tight;
            colorbar;
            
            subplot(1,4,3);
            imagesc(imag(grid_cospectrum(:,:,ik2p,ik3p)));
            axis equal tight;
            colorbar;

            subplot(1,4,4);
            imagesc(imag(R_k_near));
            axis equal tight;
            colorbar;
        end
    end
    Q_proj{1,1,1,1} = Q_proj_00;
    Q_proj          = cell2mat(Q_proj);

    %% find nearest positive-definite solution 
    % solution satisfies the boundary conditions and continuity
    % solution is nearest to uiuj_covariance in the least-squares
    % sense, weighted by factor of rho(x,x',y,z)
    fprintf('solving with constraints and positive definite condition...\n');
    tic;
    % choose weights in inverse proportion to statistical uncertainty
    rho_x           = repmat(rdf_x_grid(:), [3 1]);% ./ sqrt(abs(grid_variance(:)));
    rho_x           = rho_x / mean(rho_x);
    CtC3B           = CtC3 * B0_xtra3_inv;
    rho_x           = rho_x .* diag(CtC3B)/geomean(abs(eig(CtC3B)));
    % weight rho_x by 1/tke
    %rho_x           = rho_x ./ abs(grid_variance(:));
    rho_xxyz        = reshape(rho_x, [3*n_basis 1 1 1]) ...
                    .*reshape(rho_x, [1 3*n_basis 1 1]) ...
                    .*reshape(rdf_y_grid, [1 1 n_x2 1]) ...
                    .*reshape(rdf_z_grid, [1 1 1 n_x3]);
    rho_xxyz(:,:,1) = sum(rho_xxyz,[3 4]);
    for m = 1 : size(rho_xxyz,1)
        rho_xxyz(m,m,1,1) = sum(rho_xxyz(m,:,1,1), 'all');
        %rho_xxyz(m,m,1,1) = sum(rho_xxyz(m,:,:,:), 'all');
    end
    
    % normalise weighting to unit norm
    %rho_xxyz        = rho_xxyz / norm(rho_xxyz,'fro') * numel(rho_xxyz);
    
    % solve in least squares sense for a positive definite solution
    [~,grid_cospectrum] = lsqresolvent(grid_cospectrum, Q_proj, rho_xxyz, niter, pgtol);
    fprintf('took %0.1f seconds\n', toc);

    %% apply POD filter to ensure consistent energy
    % we re-weight the eigenvalues of all the POD modes to give a
    % total signal energy consistent with unbiased estimate
    target_ke       = sum(grid_variance);
    Rij0            = mean(real(grid_cospectrum), [3 4]);% correlation plane at x2=x3=0
    total_ke        = trace(Rij0);
    fprintf('total signal energy = %g\n', total_ke);
    fprintf('target signal energy= %g\n', target_ke);

    %% ensure mirror symmetry in plane x3=0
    % under the mirror symmetry transformation in x3=0
    %   x1 -> x1, x2 -> x2, x3 -> -x3
    %   x1 -> x1, k2 -> k2, k3 -> -k3
    %    u -> u ,  v -> v ,  w -> -w
    % hence:
    %   Rij(x1', x1, kx2, kx3) = Rij(x1', x1, kx2, -kx3)
    %       for (i,j) = (1,1), (2,2), (3,3), (1,2), (2,1)
    % and
    %   Rij(x1', x1, kx2, kx3) =-Rij(x1', x1, kx2, -kx3)
    %       for (i,j) = (1,3), (3,1), (2,3), (3,2)
    fprintf('enforcing mirror symmetry...\n');
    ik3p            = 1 : n_x3;
    ik3m            = knnsearch(obj.k3vec(:), -obj.k3vec(:), 'K', 1);
    grid_cospectrum = reshape(grid_cospectrum, [n_basis 3 n_basis 3 n_x2 n_x3]);
    for i = 1 : 3
        for j = 1 : 3
            flipsign        = (1 - 2*(i==3)) * (1 - 2*(j==3));
            grid_cospectrum(:,i,:,j,:,ik3p)  = 1/2*(grid_cospectrum(:,i,:,j,:,ik3p) + flipsign * grid_cospectrum(:,i,:,j,:,ik3m));
        end
    end
    grid_cospectrum = reshape(grid_cospectrum, [n_basis*3 n_basis*3 n_x2 n_x3]);

    %% finalise solution
    % transform back to spline coefficient space
    alpha_cospectrum= pagemtimes(grid_cospectrum, B0_xtra3_inv');
    alpha_cospectrum= pagemtimes(B0_xtra3_inv, alpha_cospectrum);
    clear grid_cospectrum;

    % reshape to [n_basis 3 n_basis 3 n_x2 n_x3]
    alpha_cospectrum= reshape(alpha_cospectrum, [n_basis 3 n_basis 3 n_x2 n_x3]);
    % permute to [n_basis n_basis n_x2 n_x 3 3] ordering
    alpha_cospectrum= permute(alpha_cospectrum, [1 3 5 6 2 4]);

    %% evaluate RDF spline coefficients
    RDF_alpha       = pagemldivide(full(CtC), pagemrdivide(obj.CtY_RDF{1}, full(CtC)));            

    %% inverse transform to get two point velocity correlation
    Rij_alpha       = ifft(ifft(alpha_cospectrum, [], 4), [], 3, 'symmetric');
    rdf_alpha       = ifft(ifft(RDF_alpha, [], 4), [], 3, 'symmetric');
    fprintf('|Im(Rij)|= %g\n', norm(imag(Rij_alpha(:))));
    fprintf('|Im(rdf)|= %g\n', norm(imag(rdf_alpha(:))));
    Rij_alpha       = real(Rij_alpha);
    rdf_alpha       = real(rdf_alpha);
    clear alpha_cospectrum RDF_alpha
    
    %% fftshift all quantities
    rdf_yz          = fftshift(rdf_yz);
    Rij_alpha       = fftshift(fftshift(Rij_alpha, 4), 3);
    rdf_alpha       = fftshift(fftshift(rdf_alpha, 4), 3);

    %% evaluate RDF on regular grid
    B0x1_grid         = full(B0x1_grid);
    rdf_grid        = tensorprod(B0x1_grid, rdf_alpha, 2, 2);
    rdf_grid        = tensorprod(B0x1_grid, rdf_grid , 2, 2);
    rdf_xx          = B0x1_grid * rdf_xx_alpha * B0x1_grid';    

    %% evaluate spline coefficients over x2, x3 dimension
    % we need a set of interpolation functions
    %   basis{dim} * alpha_dim(:)
    % that interpolate along each dimension
    B0x2_grid       = obj.splinebasis([0;0;1;0] * obj.x2vec);
    B1x2_grid       = obj.splinebasis([0;0;1;0] * obj.x2vec, [0 0 1 0]);
    B0x3_grid       = obj.splinebasis([0;0;0;1] * obj.x3vec);
    B1x3_grid       = obj.splinebasis([0;0;0;1] * obj.x3vec, [0 0 0 1]);
    B0x2_grid       = full(B0x2_grid{3});% basis function over x2
    B0x3_grid       = full(B0x3_grid{4});% basis function over x3
    B1x2_grid       = full(B1x2_grid{3});% first derivative over x2
    B1x3_grid       = full(B1x3_grid{4});% first derivative over x3
    
    % solve for spline coefficients
    %   B * alpha(:,k) = Rij(:,k) for all k = 1 : n_k
    %   B'* alpha(:,1) = d/dx Rij(:,k)
    % solve along third dimension x2
    % evaluate derivatives
    k2              = reshape(+1i * obj.k2vec, [1 1 n_x2 1]);
    Rij_alpha_dx2   = ifft(k2 .* fft(Rij_alpha,[],3), [], 3);
    Rij_alpha_dx2   = Rij_alpha_dx2(:,:,[1 end],:,:,:);
    basis           = [B0x2_grid; B1x2_grid([1 end],:)];
    Rij_alpha       = mldividen(basis, cat(3, Rij_alpha, Rij_alpha_dx2), 3);
    % solve along fourth dimension x3
    k3              = reshape(+1i * obj.k3vec, [1 1 1 n_x3]);
    Rij_alpha_dx3   = ifft(k3 .* fft(Rij_alpha,[], 4), [], 4);
    Rij_alpha_dx3   = Rij_alpha_dx3(:,:,:,[1 end],:,:);
    basis           = [B0x3_grid; B1x3_grid([1 end],:)];
    Rij_alpha       = mldividen(basis, cat(4, Rij_alpha, Rij_alpha_dx3), 4);
    % save
    obj.alphaR      = reshape(Rij_alpha, [prod(obj.n_basis) 9]);

    %% interpolate coefficients at grid points
    % Rij_alpha is ordered (x1'alpha x1alpha x2alpha x3alpha i j)
    Rij_grid        = tensorprod(B0x3_grid, Rij_alpha, 2, 4); % -> x3 x1'alpha x1alpha x2alpha i j
    Rij_grid        = tensorprod(B0x2_grid, Rij_grid , 2, 4); % -> x2 x3 x1'alpha x1alpha i j
    Rij_grid        = tensorprod(B0x1_grid, Rij_grid , 2, 4); % -> x1alpha x2 x3 x1'alpha i j
    Rij_grid        = tensorprod(B0x1_grid, Rij_grid , 2, 4); % -> x1'alpha x1alpha x2 x3 i j
end
