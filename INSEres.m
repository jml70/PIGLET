function [dwdt_res, dwdt_lhs, dwdt_rhs] = INSEres(u_t, x1, x2, x3, t, nu)
    % [dwdt_res, dwdt_lhs, dwdt_rhs] = inseres(u_t, x1, x2, x3, t, nu)
    %
    % evaluate residual of incompressible Navier Stokes equation in
    % vorticity form, based on time-series measurement of velocity field
    %
    % Input:
    %   u_t     (1,:)     cell array containing velocity field
    %   u_t{i}  (:,:,:,3)   velocity field on regular grid
    %   x1      (1,:)       grid spacing in x1 direction
    %   x2      (1,:)       grid spacing in x2 direction
    %   x3      (1,:)       grid spacing in x3 direction
    %   t       (1,:)       time coordinate
    %   nu      (1,1) = 0   kinematic viscosity
    % Output:
    %   dwdt_res(n_t, 1)    cell array containing residual between RHS and LHS of INSE
    %   dwdt_rhs(n_t, 1)    cell array containing RHS of INSE in vorticity form
    %   dwdt_lhs(n_t, 1)    cell array containing LHS of INSE in vorticity form
    arguments
        u_t     (1,:)   cell       
        x1      (1,:)
        x2      (1,:)
        x3      (1,:)
        t       (1,:)
        nu      (1,1) = 0
    end

    n_t         = length(t);
    dx1         = mean(diff(x1));
    dx2         = mean(diff(x2));
    dx3         = mean(diff(x3));

    %% evaluate RHS of vorticity transport equation
    dwdt_lhs    = cell(1,n_t);
    dwdt_rhs    = cell(1,n_t);
    dwdt_res    = cell(1,n_t);
    for it = 1 : n_t
        u_field     = u_t{it};% velocity
        w_field     = curln(u_field, dx1, dx2, dx3);% vorticity
        l_field     = cross(u_field, w_field, 4);   % u x w
        dwdt_rhs{it}= curln(l_field, dx1, dx2, dx3);% curl(u x w)
        dwdt_rhs{it}= dwdt_rhs{it} + nu*lap(w_field,dx1,dx2,dx3);% add viscous contribution
        % evaluate time gradient of vorticity field with second order accuracy
        i1          = max(1, it-1);
        i2          = min(it+1,n_t);
        dudt_field  = (u_t{i2}-u_t{i1})/(t(i2)-t(i1));% du/dt
        dwdt_lhs{it}= curln(dudt_field, dx1, dx2, dx3);% dw/dt
        % residual between lhs and rhs  is used for Kriging
        dwdt_res{it}= dwdt_rhs{it} - dwdt_lhs{it};
    end