function makeGrid(obj, x1, x2, x3, x1wall)
    % makeGrid(x1,x2,x3)
    %
    % create a coordinate system based on performing reconstructions (and
    % training data) on a grid (x1,x2,x3)
    %
    % Input:
    %   x1      (1,:)   spline collocation points
    %   x2      (1,:)   uniform grid collocation points in x2
    %   x3      (1,:)   uniform grid collocation points in x3
    %   x1wall  (1,:)   locations of non-slip boundary
    arguments
        obj     (1,1)   GPChannelFlowCorrelation
        x1      (1,:)   double
        x2      (1,:)   double {issorted(x2,'strictascend')}
        x3      (1,:)   double {issorted(x3,'strictascend')}
        x1wall  (1,:)   double
    end

    %% initialise coordinate vectors for training grid
    % add extra elements into x1 to make spline coefficients invertible 
    x1brk       = unique([obj.xwall, x1]); % spline break points, ascending order
    x1xtra      = sort([x1brk, 1/2*sum(x1brk(1:2)), 1/2*sum(x1brk([end-1,end]))]);
    obj.x1vec   = x1xtra;
    obj.x2vec   = x2;
    obj.x3vec   = x3;
    obj.n_x     = [length(obj.x1vec) length(obj.x2vec) length(obj.x3vec)];

    %% initialise wall boundary condition points
    obj.xwall   = x1wall;
    obj.n_wall  = length(obj.xwall);

    %% define knots for splines in x1 dimension
    k           = obj.splineorder+1;
    obj.knots   = {augknt(x1brk,k)};
    obj.n_knots = length(obj.knots{1});
    obj.n_basis = obj.n_knots - k; 
    obj.basisDimension=1;
    
    %% initialise coordinate vectors for two-point correlation
    dx2         = mean(diff(x2));
    dx3         = mean(diff(x3));
    obj.r1vec   = x1;
    obj.r2vec   = (-obj.n_x(2)+1:obj.n_x(2)-1) * dx2;
    obj.r3vec   = (-obj.n_x(3)+1:obj.n_x(3)-1) * dx3;
    L2          = length(obj.r2vec) * dx2;
    L3          = length(obj.r3vec) * dx3;
    obj.n_r     = [length(obj.r1vec) length(obj.r2vec) length(obj.r3vec)];
    
    %% corresponding wavenumber axis for Fourier representation
    obj.n_k2    = obj.n_r(2);
    obj.n_k3    = obj.n_r(3);% defined for convenience
    obj.k2vec   = [0:obj.n_x(2)-1, -obj.n_x(2)+1:-1] * 2*pi/L2;
    obj.k3vec   = [0:obj.n_x(3)-1, -obj.n_x(3)+1:-1] * 2*pi/L3;

    %% define domain size
    % size of domain
    obj.domain  = [max(obj.knots{1})-min(obj.knots{1}), L2, L3];
    % limits of domain
    obj.domain_lim=[min(obj.knots{1}), -L2/2, -L3/2;
                    max(obj.knots{1}), +L2/2, +L3/2];

    % %% find weights which bias training data
    % weight_x2           = ones(1, obj.n_x(2));
    % weight_x3           = ones(1, obj.n_x(3));
    % rho_x2_four         = fft(weight_x2, obj.n_k2, 2);
    % rho_x3_four         = fft(weight_x3, obj.n_k3, 2);
    % obj.rho_train_x2    = ifft(abs(rho_x2_four).^2, 'symmetric');
    % obj.rho_train_x3    = ifft(abs(rho_x3_four).^2, 'symmetric');