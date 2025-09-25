function [u_field, p_field, up, ap] = INSEfit(x1, x2, x3, u_mean, u_var, pos, vel, acc, nu, opts)
    % apply FlowFit procedure with velocity uncertainty penalty from
    % kriging
    %
    % Input:
    %   x1      (1,:)       % x1 coordinate of solution, including domain boundary
    %   x2      (1,:)       % x2 coordinate
    %   x3      (1,:)       % x3 coordinate
    %   u_mean  (:,:,:,3)   % central estimate of the velocity field
    %   u_std   (:,:,:,3)   % uncertainty in estimate of velocity field
    %   pos     (3,:)       % position of control points for acceleration
    %   vel     (3,:)       % position
    %   acc     (3,:)       % position of control points for velocity
    %   nu      (1,1)       % kinematic viscosity
    % Output:
    %   ufield  (:,:,:,3)   estimated velocity field, incorporating 
    %   pfield  (:,:,:,3)   estimated pressure field
    %   up      (3,:)       estimated velocity sampled on tracer positions
    %   ap      (3,:)       estimated acceleration sampled on tracer positions
    arguments
        x1      (1,:)       % x1 coordinate of solution, including domain boundary
        x2      (1,:)       % x2 coordinate
        x3      (1,:)       % x3 coordinate
        u_mean  (:,:,:,3)   % central estimate of the velocity field
        u_var   (:,:,:,3)   % uncertainty in estimate of velocity field
        pos     (3,:)       % position of control points for acceleration
        vel     (3,:)       % position
        acc     (3,:)       % position of control points for velocity
        nu      (1,1)       % kinematic viscosity
        opts    (1,1)       % optimisation parameters
    end
    
    n_part  = size(pos,2);
    assert(size(vel,2) == n_part, 'velocity data must be same size as position');
    assert(size(acc,2) == n_part, 'acceleration data must be same size as position');
    n_grid  = size(u_mean, 1:3);
    assert(isequal(size(u_var), size(u_mean)), 'expected mean and standard uncertainty to be same size');
    
    %% unpack optimisation state vector
    function x = pack(u_field, p_BC)
        x = [u_field(:); p_BC(:)];
    end

    function [u_field, p_BC] = unpack(x)
        % unpack optimisation state vector
        n_u     = numel(u_mean);
        u_field = reshape(x(1:n_u), size(u_mean));
        p_BC    = x((n_u+1):end);
        p_BC    = p_BC(:);
    end
    
    %% optimisation objective function
    function [f,grad] = objective(x)
        [u, bc]     = unpack(x);
        if nargout < 2
            f       = INSEresidual(x1, x2, x3, u_mean, u_var, u, bc, pos, vel, acc, nu, opts.gamma);
        else
            [f,grad]= INSEresidual(x1, x2, x3, u_mean, u_var, u, bc, pos, vel, acc, nu, opts.gamma);
        end
    end

    %% initial guess: zero perturbation
    n_p_BC          = prod(n_grid) - prod(n_grid-2);
    u_prime0        = zeros(size(u_mean));
    p_BC0           = zeros(n_p_BC,1);
    
    %% solve minimisation problem 
    % provide default optimiser options
    if ~isfield(opts,'maxIts')
        opts.maxIts = 1000;
    end
    if ~isfield(opts,'pgtol')
        opts.pgtol  = 1e-6;% tolerance on gradient for convergence on 
    end
    if ~isfield(opts, 'factr')
        opts.factr  = 1e1;  % see lbfgsb source code. "1e1 for high accuracy"
    end
    if ~isfield(opts, 'm')
        opts.m      = 10;% Number of limited-memory vectors to use in the algorithm
    end
    % initial condition is 
    opts.x0         = pack(u_prime0, p_BC0);% initial condition
    lb              = -inf(size(opts.x0));
    ub              = +inf(size(opts.x0));
    % invoke solver
    [x,res1,info]   = lbfgsb(@objective, lb(:), ub(:), opts);
    fprintf('final residual:  %10.3g\n', res1);
    disp(info);
    
    %% unpack solution
    % unpack solution
    [u_prime,p_BC]  = unpack(x);
    % solve for pressure field condition
    [res11,~,p_field,up,ap]= INSEresidual(x1, x2, x3, u_mean, u_var, u_prime, p_BC, pos, vel, acc, nu, opts.gamma);
    fprintf('final residual:  %10.3g %10.3g\n', res1, res11);
    disp(p_BC(1:10)');
    u_field         = u_mean + u_prime;         % updated velocity field
end

